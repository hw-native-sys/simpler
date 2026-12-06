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

#include "native_run_urma_test_support.h"

struct ChipRunLaneTestPeer {
    static void set_parked_wait_hook(ChipRunLane &lane, std::function<void()> hook) {
        lane.set_parked_wait_hook_for_test(std::move(hook));
    }
};

namespace native_admission_test {
namespace {

TEST(HbgUrmaNativeRun, TerminalCompletionQueryObservesStoppedChipWithoutScanningUrma) {
    FaultDomain domain;
    FaultRunner runner(domain, false, UrmaFault::HostReceipt);
    runner.urma_comm_context()->handle = &domain;
    Attempt call(runner, 0, 1);
    runner.operand = reinterpret_cast<uint64_t>(call.bytes.data());
    call.args.add_scalar(domain.addr());
    ASSERT_EQ(call.prepare(), 0);
    ASSERT_EQ(simpler_launch_run(&runner, call.storage), 0);
    auto &state = *static_cast<NativeRunContext<DeviceRunnerBase> *>(call.storage);
    auto &prepared = *state.active_execution->prepared;
    ASSERT_TRUE(prepared.resources_owned);
    ASSERT_FALSE(prepared.physical_complete);
    const auto query = [&] {
        return simpler_query_run_completion(&runner, call.storage);
    };

    EXPECT_EQ(query(), SIMPLER_NATIVE_RUN_POLL_NOT_READY);
    EXPECT_EQ(runner.poll_calls, 1);
    EXPECT_EQ(domain.drain_checks, 0);

    prepared.physical_complete = true;
    EXPECT_EQ(query(), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    EXPECT_EQ(domain.drain_checks, 0);
    EXPECT_EQ(simpler_poll_run(&runner, call.storage), SIMPLER_NATIVE_RUN_POLL_NOT_READY);
    EXPECT_EQ(domain.drain_checks, 1);
    domain.set_cqe(domain.row, 0, true, 1);
    EXPECT_EQ(query(), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    EXPECT_EQ(domain.drain_checks, 1);
    EXPECT_EQ(simpler_poll_run(&runner, call.storage), SIMPLER_NATIVE_RUN_POLL_ERROR);
    EXPECT_EQ(domain.drain_checks, 2);
    domain.set_cqe(domain.row, 0, true);
    EXPECT_EQ(query(), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    EXPECT_EQ(runner.poll_calls, 1);
    EXPECT_EQ(domain.drain_checks, 2);
    EXPECT_EQ(runner.drain_calls, 0);
    EXPECT_FALSE(state.execution_retired);
    EXPECT_TRUE(prepared.resources_owned);
    EXPECT_TRUE(domain.queue_active);
    EXPECT_EQ(domain.released, 0);

    EXPECT_EQ(simpler_finalize_run(&runner, call.storage), SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED);
    EXPECT_FALSE(domain.queue_active);
    EXPECT_EQ(domain.released, 1);
}

TEST(HbgUrmaNativeRun, CompletionQueryKeepsBorrowedStreamAndNonUrmaPolls) {
    for (const bool bind_urma : {false, true}) {
        SCOPED_TRACE(bind_urma);
        FaultDomain domain;
        FaultRunner runner(domain, false, UrmaFault::HostReceipt);
        runner.urma_comm_context()->handle = &domain;
        int caller_stream = 0;
        Attempt call(runner, 0, 1);
        runner.operand = reinterpret_cast<uint64_t>(call.bytes.data());
        call.args.add_scalar(bind_urma ? domain.addr() : 0);
        ASSERT_EQ(call.prepare(), 0);
        const int rc = bind_urma ? simpler_launch_run_on_stream(&runner, call.storage, &caller_stream, nullptr) :
                                   simpler_launch_run(&runner, call.storage);
        ASSERT_EQ(rc, 0);
        auto &state = *static_cast<NativeRunContext<DeviceRunnerBase> *>(call.storage);
        auto &prepared = *state.active_execution->prepared;
        ASSERT_FALSE(state.caller_owns_submission);
        ASSERT_EQ(prepared.caller_stream != nullptr, bind_urma);
        ASSERT_EQ(!state.host_api.urma.domains.empty(), bind_urma);
        ASSERT_TRUE(prepared.resources_owned);
        prepared.physical_complete = true;
        domain.set_cqe(domain.row, 0, true);

        EXPECT_EQ(simpler_query_run_completion(&runner, call.storage), SIMPLER_NATIVE_RUN_POLL_NOT_READY);
        EXPECT_EQ(runner.poll_calls, 1);
        EXPECT_EQ(domain.drain_checks, 0);
        EXPECT_FALSE(state.execution_retired);
        EXPECT_EQ(simpler_finalize_run(&runner, call.storage), 0);
    }
}

TEST(HbgUrmaNativeRun, CooperativeTimeoutSurfacesStreamErrorAndRetainsDomain) {
    expect_harness_exit(false, UrmaFault::Timeout, [](HostReceiptHarness &h) {
        h.mark_chip_stopped();
        h.runner.set_stream_wait_budget(5);
        while (!h.run.progress_observation()) {}
        EXPECT_TRUE(h.run.done());
        EXPECT_TRUE(h.lane.poisoned());
        EXPECT_EQ(h.runner.drain_calls, 1);
        EXPECT_EQ(h.domain.released, 0);
        EXPECT_TRUE(h.domain.queue_active);
        EXPECT_TRUE(h.carrier->urma_timeout_logged);
        const auto snap = h.carrier->host_api.urma.last_pending_snapshot();
        EXPECT_TRUE(
            snap.has_value() && snap->valid && snap->domain_index == 0 && snap->row == h.domain.row &&
            snap->sq_head == 1 && snap->sq_tail == 0 && snap->submitted_cqe == 1 && snap->cq_tail == 0
        );
        EXPECT_THROW(h.worker.free(h.runner.operand), std::runtime_error);
        expect_throws_runtime_error(
            [&] {
                (void)h.run.wait_until(ChipRun::Deadline::max());
            },
            std::to_string(h.runner.status), false, "wait incomplete"
        );
    });
}

TEST(HbgUrmaNativeRun, CooperativeObservationLateCqeAndBusyStreamLifecycle) {
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        h.mark_chip_stopped();
        h.runner.set_stream_wait_budget(250);
        h.domain.complete_on_check = 4;
        EXPECT_FALSE(h.run.progress_observation());
        while (!h.run.progress_observation()) {}
        EXPECT_EQ(h.domain.drain_checks, 4);
        EXPECT_FALSE(h.lane.poisoned());
        EXPECT_TRUE(h.run.wait_until(ChipRun::Deadline::max()));
        EXPECT_FALSE(h.domain.queue_active);
        EXPECT_EQ(h.domain.released, 1);
        EXPECT_NO_THROW(h.worker.free(h.runner.operand));
    });
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        h.mark_chip_stopped();
        h.runner.set_stream_wait_budget(5);
        h.runner.complete_cqe_on_drain = true;
        h.observe_until_urma_timeout();
        EXPECT_FALSE(h.run.done());
        EXPECT_FALSE(h.lane.poisoned());
        EXPECT_EQ(h.runner.drain_calls, 0);
        EXPECT_FALSE(h.carrier->execution_drain_finished);
        EXPECT_EQ(simpler_wait_run(&h.runner, h.carrier), 0);
        EXPECT_TRUE(h.run.wait_until(ChipRun::Deadline::max()));
        EXPECT_TRUE(h.run.done());
        EXPECT_FALSE(h.lane.poisoned());
        EXPECT_EQ(h.runner.drain_calls, 1);
        EXPECT_FALSE(h.domain.queue_active);
        EXPECT_EQ(h.domain.sq_tail[h.domain.row], 1u);
        EXPECT_EQ(h.domain.cq_tail[h.domain.row], 1u);
        EXPECT_EQ(h.domain.cq_doorbell[h.domain.row], 1u);
        EXPECT_EQ(h.domain.released, 1);
        EXPECT_NO_THROW(h.worker.free(h.runner.operand));
    });
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        h.mark_chip_stopped();
        h.runner.set_stream_wait_budget(0);
        h.runner.retire_busy_count = 4;
        h.domain.complete_on_check = 1;
        int complete = 0;
        for (int i = 0; i < 4; ++i) {
            ASSERT_EQ(simpler_progress_run_observation(&h.runner, h.carrier, &complete), 0);
            EXPECT_EQ(complete, 0);
            EXPECT_FALSE(h.carrier->urma_observation_deadline.has_value());
        }
        ASSERT_EQ(simpler_progress_run_observation(&h.runner, h.carrier, &complete), 0);
        EXPECT_EQ(complete, 1);
        EXPECT_TRUE(h.run.wait_until(ChipRun::Deadline::max()));
        EXPECT_EQ(h.domain.released, 1);
        EXPECT_NO_THROW(h.worker.free(h.runner.operand));
    });
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        h.mark_chip_stopped();
        h.runner.stream_verdict_ready = false;
        h.runner.set_stream_wait_budget(5);
        h.observe_until_urma_timeout();
        EXPECT_EQ(h.runner.drain_calls, 0);
        EXPECT_FALSE(h.lane.poisoned());
        EXPECT_FALSE(h.carrier->execution_drain_finished);
        h.runner.stream_verdict_ready = true;
        h.domain.set_cqe(h.domain.row, 0, true);
        EXPECT_TRUE(h.run.progress_observation());
        EXPECT_TRUE(h.run.wait_until(ChipRun::Deadline::max()));
        EXPECT_EQ(h.domain.released, 1);
        EXPECT_NO_THROW(h.worker.free(h.runner.operand));
    });
}

TEST(HbgUrmaNativeRun, CooperativeTimeoutSecondWaitThenRecoverAndNextRun) {
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        h.mark_chip_stopped();
        h.runner.set_stream_wait_budget(5);
        h.observe_until_urma_timeout();
        EXPECT_FALSE(h.run.done());
        EXPECT_FALSE(h.lane.poisoned());
        EXPECT_EQ(h.runner.drain_calls, 0);
        EXPECT_FALSE(h.carrier->execution_drain_finished);
        EXPECT_EQ(h.domain.released, 0);
        EXPECT_TRUE(h.domain.queue_active);
        EXPECT_THROW(h.worker.free(h.runner.operand), std::runtime_error);
        EXPECT_THROW((void)h.run.wait_until(ChipRun::Deadline::max()), NativeRunWaitIncomplete);
        EXPECT_EQ(h.runner.drain_calls, 0);
        EXPECT_FALSE(h.carrier->execution_drain_finished);
        EXPECT_EQ(h.carrier->verdict.code, 0);
        EXPECT_FALSE(h.run.done());
        EXPECT_FALSE(h.lane.poisoned());
        EXPECT_EQ(h.domain.released, 0);
        EXPECT_TRUE(h.domain.queue_active);
        EXPECT_THROW(h.worker.free(h.runner.operand), std::runtime_error);
        h.domain.set_cqe(h.domain.row, 0, true);
        EXPECT_TRUE(h.run.wait_until(ChipRun::Deadline::max()));
        EXPECT_TRUE(h.run.done());
        EXPECT_FALSE(h.lane.poisoned());
        EXPECT_EQ(h.runner.drain_calls, 0);
        EXPECT_FALSE(control().observed_streams.empty());
        EXPECT_EQ(h.domain.released, 1);
        EXPECT_FALSE(h.domain.queue_active);
        EXPECT_EQ(h.domain.sq_tail[h.domain.row], 1u);
        EXPECT_EQ(h.domain.cq_tail[h.domain.row], 1u);
        EXPECT_EQ(h.domain.cq_doorbell[h.domain.row], 1u);
        auto next = h.lane.submit(1, h.args, h.config, PipelineSlotLease{0, 0, 2}, 2, 2);
        EXPECT_TRUE(next.launched());
        EXPECT_EQ(h.worker.native_runs_.size(), 1u);
        auto &next_storage = h.worker.native_runs_.begin()->second->storage;
        auto *next_carrier = static_cast<OnboardNativeRunContext *>(next_storage.data());
        next_carrier->active_execution->prepared->physical_complete = true;
        h.domain.set_cqe(h.domain.row, 1, true);
        EXPECT_TRUE(next.wait_until(ChipRun::Deadline::max()));
        EXPECT_EQ(h.domain.released, 2);
        EXPECT_FALSE(h.lane.poisoned());
        EXPECT_NO_THROW(h.worker.free(h.runner.operand));
    });
}

TEST(HbgUrmaNativeRun, FiniteWaitSeesStoppedStreamErrorBeforeCooperativeDrainDeadline) {
    expect_harness_exit(false, UrmaFault::Finish, [](HostReceiptHarness &h) {
        h.inject_sync_only_stream_error(507018, 5000);
        ASSERT_FALSE(h.run.progress_observation_nonblocking());
        ASSERT_FALSE(h.run.verdict_probe_pending());
        expect_throws_runtime_error(
            [&] {
                (void)h.run.wait_until(ChipRun::Clock::now() + std::chrono::milliseconds(100));
            },
            "507018", true
        );
        EXPECT_FALSE(h.carrier->urma_timeout_logged);
        EXPECT_TRUE(h.run.error_finish_deferred());
        EXPECT_EQ(h.runner.drain_calls, 0);
        EXPECT_EQ(h.domain.released, 0);
    });
}

TEST(HbgUrmaNativeRun, StoppedVerdictPublishesSdkErrorBeforeDiagnosticRead) {
    using namespace std::chrono_literals;
    expect_harness_exit(
        false, UrmaFault::HostReceipt, {.host_output = true},
        [](HostReceiptHarness &h) {
            const auto sentinel = h.host_sentinel;
            h.inject_sync_only_stream_error(507018, 5000);
            h.runner.use_stream_fence_drain = true;
            control().stream_sync_timeouts.clear();
            ASSERT_EQ(h.runner.prepare_result_cached(h.identity.pipeline_slot, h.identity.run_epoch), 0);
            const auto storage = h.runner.result_region(h.identity.pipeline_slot, h.identity.run_epoch);
            ASSERT_NE(storage.device_ptr, nullptr);
            auto &result = static_cast<NativeInvocationResultStorage *>(storage.device_ptr)->result;
            result.published = h.identity.run_epoch;
            result.verdict = static_cast<uint32_t>(DeviceRunVerdict::Error);
            result.completion_code = runtime_status_from_error_code(SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
            result.code_source = static_cast<uint32_t>(DeviceRunCodeSource::Header);
            ASSERT_NO_FATAL_FAILURE(expect_stopped_verdict_probe_pending(h));

            std::atomic<int> reads{0};
            std::promise<void> read_entered, allow_read;
            auto entered = read_entered.get_future();
            auto release = allow_read.get_future().share();
            std::future<bool> probe;
            std::future<void> cleanup;
            auto unblock = RAIIScopeGuard([&] {
                allow_read.set_value();
                native_admission_transport::set_d2h_hook({});
            });
            native_admission_transport::set_d2h_hook([&](const void *src, uint64_t) {
                if (src == storage.device_ptr) {
                    if (++reads == 1) read_entered.set_value();
                    release.wait();
                }
                return 0;
            });
            probe = std::async(std::launch::async, [&] {
                return h.run.probe_stopped_verdict();
            });
            ASSERT_EQ(probe.wait_for(2s), std::future_status::ready) << "diagnostic D2H blocked SDK error publication";
            ASSERT_TRUE(probe.get());
            expect_throws_runtime_error(
                [&] {
                    h.run.raise_if_failed();
                },
                "507018", true
            );
            EXPECT_EQ(reads.load(), 0);
            EXPECT_EQ(h.domain.released, 0);
            EXPECT_TRUE(h.domain.queue_active);
            EXPECT_THROW(h.worker.free(h.runner.operand), std::runtime_error);
            EXPECT_EQ(h.host_sentinel, sentinel);

            ASSERT_EQ(control().stream_sync_timeouts.size(), 1u);
            control().stream_sync_rc = 0;
            h.domain.set_cqe(h.domain.row, 0, true);
            ASSERT_EQ(simpler_poll_run(&h.runner, h.carrier), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
            cleanup = std::async(std::launch::async, [&] {
                expect_throws_runtime_error(
                    [&] {
                        h.lane.close();
                    },
                    "507018", true
                );
            });
            ASSERT_EQ(entered.wait_for(2s), std::future_status::ready);
            EXPECT_EQ(h.runner.drain_calls, 1);
            EXPECT_EQ(h.runner.recovery_calls, 0);
            EXPECT_EQ(h.domain.released, 0);
            EXPECT_EQ(h.host_sentinel, sentinel);
            allow_read.set_value();
            cleanup.get();
            unblock.dismiss();
            native_admission_transport::set_d2h_hook({});
            EXPECT_EQ(control().stream_sync_timeouts.size(), 1u);
            EXPECT_EQ(h.runner.recovery_calls, 1);
            EXPECT_EQ(h.runner.recovery_rc, 507018);
            EXPECT_EQ(reads.load(), 1);
            EXPECT_EQ(h.domain.released, 1);
            EXPECT_TRUE(h.worker.native_runs_.empty());
            EXPECT_NO_THROW(h.worker.free(h.runner.operand));
            EXPECT_EQ(h.host_sentinel, sentinel);
        },
        "Observed runtime status: -103"
    );
}

TEST(HbgUrmaNativeRun, StoppedVerdictPublishesRuntimeStreamTimeoutBeforeLateCqe) {
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        constexpr int stream_budget_ms = 25;
        h.runner.set_stream_wait_budget(stream_budget_ms);
        h.runner.use_base_nonblocking_query = true;
        control().stream_query_rc = 0;
        control().stream_sync_rc = ACL_ERROR_RT_STREAM_SYNC_TIMEOUT;
        control().stream_sync_timeouts.clear();

        ASSERT_NO_FATAL_FAILURE(expect_stopped_verdict_probe_pending(h));
        EXPECT_TRUE(control().stream_sync_timeouts.empty());
        ASSERT_TRUE(h.run.probe_stopped_verdict());
        EXPECT_EQ(control().stream_sync_timeouts, (std::vector<int32_t>{stream_budget_ms}));
        ASSERT_NO_FATAL_FAILURE(expect_stopped_verdict_released_after_cqe(h, ACL_ERROR_RT_STREAM_SYNC_TIMEOUT));
    });
}

TEST(HbgUrmaNativeRun, CooperativeNonblockingObservationDefersDrainAndRetainsOwner) {
    expect_harness_exit(false, UrmaFault::Finish, [](HostReceiptHarness &h) {
        h.runner.nonblocking_error = 507018;
        h.runner.status = 507018;
        {
            std::lock_guard<std::mutex> lock(h.runner.drain_gate_mu);
            h.runner.block_drain = true;
        }
        h.mark_chip_stopped();
        h.runner.set_stream_wait_budget(5);
        while (!h.run.progress_observation_nonblocking()) {}
        EXPECT_EQ(h.runner.drain_calls, 0);
        EXPECT_TRUE(h.run.done());
        EXPECT_TRUE(h.run.lane_poisoned());
        EXPECT_TRUE(h.run.owner_recovery_required());
        EXPECT_EQ(h.domain.released, 0);
        EXPECT_THROW(h.worker.free(h.runner.operand), std::runtime_error);
        expect_throws_runtime_error(
            [&] {
                h.run.raise_if_failed();
            },
            "507018"
        );
        h.runner.release_drain_gate();
        expect_throws_runtime_error(
            [&] {
                (void)h.run.wait_until(ChipRun::Deadline::max());
            },
            "507018"
        );
        EXPECT_EQ(h.runner.drain_calls, 1);
    });
}

TEST(HbgUrmaNativeRun, FailedCqeThenReadyRetainsVerdictAcrossWaitAndFinalize) {
    enum class Entry { Wait, Finalize, RetireThenWait };
    for (const auto entry : {Entry::Wait, Entry::Finalize, Entry::RetireThenWait}) {
        for (const int stream_rc : {0, 507018}) {
            SCOPED_TRACE(static_cast<int>(entry));
            SCOPED_TRACE(stream_rc);
            expect_harness_exit(false, UrmaFault::HostReceipt, {.host_output = true}, [&](HostReceiptHarness &h) {
                const auto sentinel = h.host_sentinel;
                ASSERT_NO_FATAL_FAILURE(h.seed_host_output(0x22));
                h.mark_chip_stopped();
                h.domain.set_cqe(h.domain.row, 0, true, 1);
                int complete = 0;
                ASSERT_EQ(
                    simpler_progress_run_observation(&h.runner, h.carrier, &complete),
                    SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED
                );
                EXPECT_EQ(complete, 0);
                EXPECT_TRUE(h.domain.queue_active);
                EXPECT_EQ(h.domain.released, 0);

                SimplerNativeRunState snapshot{};
                const int checks = h.domain.drain_checks;
                const auto queries = control().observed_streams.size();
                ASSERT_EQ(simpler_inspect_run_state(&h.runner, h.carrier, &snapshot), 0);
                EXPECT_EQ(snapshot.chip_stopped, 1);
                EXPECT_EQ(snapshot.last_use_proved, 0);
                EXPECT_EQ(snapshot.verdict_origin, SIMPLER_RUN_VERDICT_OFFCHIP_ENGINE);
                EXPECT_EQ(snapshot.verdict_code, SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED);
                EXPECT_EQ(h.domain.drain_checks, checks);
                EXPECT_EQ(control().observed_streams.size(), queries);
                h.domain.set_cqe(h.domain.row, 0, true);
                h.runner.status = stream_rc;
                const int expected = stream_rc == 0 ? SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED : stream_rc;
                if (entry == Entry::RetireThenWait) {
                    ASSERT_EQ(simpler_poll_run(&h.runner, h.carrier), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
                    EXPECT_TRUE(h.carrier->execution_retired);
                    EXPECT_FALSE(h.carrier->execution_drain_finished);
                }
                if (entry != Entry::Finalize) {
                    EXPECT_EQ(simpler_wait_run(&h.runner, h.carrier), expected);
                    ASSERT_EQ(simpler_inspect_run_state(&h.runner, h.carrier, &snapshot), 0);
                    EXPECT_EQ(snapshot.last_use_proved, 0);
                    EXPECT_EQ(snapshot.verdict_code, expected);
                    EXPECT_EQ(
                        snapshot.verdict_origin,
                        stream_rc == 0 ? SIMPLER_RUN_VERDICT_OFFCHIP_ENGINE : SIMPLER_RUN_VERDICT_EXECUTION_STREAM
                    );
                }
                EXPECT_EQ(simpler_finalize_run(&h.runner, h.carrier), expected);
                EXPECT_EQ(h.host_sentinel, sentinel);
                EXPECT_EQ(h.domain.cq_tail[h.domain.row], 1u);
                EXPECT_FALSE(h.domain.queue_active);
                EXPECT_EQ(h.domain.released, 1);
                EXPECT_NE(simpler_inspect_run_state(&h.runner, h.carrier, &snapshot), 0);
                ASSERT_TRUE(consume_proved_last_use(h.carrier, get_runtime_size(), h.identity.run_epoch, &snapshot));
                EXPECT_EQ(snapshot.last_use_proved, 1);
                EXPECT_EQ(snapshot.verdict_code, expected);
                EXPECT_EQ(
                    snapshot.verdict_origin,
                    stream_rc == 0 ? SIMPLER_RUN_VERDICT_OFFCHIP_ENGINE : SIMPLER_RUN_VERDICT_EXECUTION_STREAM
                );
                EXPECT_FALSE(consume_proved_last_use(h.carrier, get_runtime_size(), h.identity.run_epoch));
            });
        }
    }

    expect_harness_exit(
        false, UrmaFault::HostReceipt,
        {.kernel_caller_stream = true, .submit_mode = SubmitMode::FrameworkObserverStream}, [](HostReceiptHarness &h) {
            ASSERT_TRUE(h.carrier->framework_transfer_eligible);
            h.mark_chip_stopped();
            h.domain.set_cqe(h.domain.row, 0, true, 1);
            ASSERT_EQ(simpler_poll_run(&h.runner, h.carrier), SIMPLER_NATIVE_RUN_POLL_ERROR);
            h.domain.set_cqe(h.domain.row, 0, true);
            ASSERT_EQ(simpler_poll_run(&h.runner, h.carrier), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
            ASSERT_EQ(
                simpler_transfer_completed_kernel_run(&h.runner, h.carrier), SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED
            );
            EXPECT_EQ(simpler_finalize_run(&h.runner, h.carrier), SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED);
            EXPECT_EQ(h.domain.released, 1);
        }
    );
}

TEST(HbgUrmaNativeRun, FullLaneSubmitDefersVerdictProbeAndFinalization) {
    expect_harness_exit(false, UrmaFault::Finish, [](HostReceiptHarness &h) {
        h.inject_sync_only_stream_error(507018);
        control().observed_streams.clear();
        control().d2h_calls = 0;
        EXPECT_THROW((void)h.lane.submit(1, h.args, h.config, PipelineSlotLease{0, 0, 2}, 2, 2), RunPreparationRefused);
        EXPECT_EQ(control().d2h_calls, 0u);
        EXPECT_TRUE(control().observed_streams.empty());
        EXPECT_EQ(h.runner.drain_calls, 0);
    });
    expect_harness_exit(false, UrmaFault::Finish, [](HostReceiptHarness &h) {
        h.runner.use_base_nonblocking_query = true;
        h.mark_chip_stopped();
        h.runner.set_stream_wait_budget(5);
        control().observed_streams.clear();
        control().stream_sync_timeouts.clear();
        control().d2h_calls = 0;
        EXPECT_THROW((void)h.lane.submit(1, h.args, h.config), RunPreparationRefused);
        EXPECT_EQ(control().d2h_calls, 0u);
        EXPECT_TRUE(control().observed_streams.empty());
        EXPECT_TRUE(control().stream_sync_timeouts.empty());
        EXPECT_EQ(h.runner.drain_calls, 0);
        EXPECT_FALSE(h.lane.poisoned());

        h.runner.status = 507018;
        control().stream_query_rc = 507018;
        control().stream_sync_rc = 507018;
        h.domain.set_cqe(h.domain.row, 0, true, 1);
        control().observed_streams.clear();
        control().d2h_calls = 0;
        EXPECT_THROW((void)h.lane.submit(1, h.args, h.config), RunPreparationRefused);
        EXPECT_EQ(h.runner.drain_calls, 0);

        expect_throws_runtime_error(
            [&] {
                (void)h.run.wait_until(ChipRun::Deadline::max());
            },
            "507018"
        );
        EXPECT_EQ(h.runner.drain_calls, 1);
        control().stream_query_rc = 0;
        control().stream_sync_rc = 0;
    });
}

TEST(HbgUrmaNativeRun, StoppedCleanVerdictSurvivesWaitAndFinalize) {
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        h.runner.use_stream_fence_drain = true;
        h.mark_chip_stopped();
        ASSERT_EQ(h.runner.prepare_result_cached(h.identity.pipeline_slot, h.identity.run_epoch), 0);
        const auto result = h.runner.result_region(h.identity.pipeline_slot, h.identity.run_epoch);
        ASSERT_NE(result.device_ptr, nullptr);
        control().stream_sync_timeouts.clear();
        control().downloads.clear();

        ASSERT_EQ(simpler_collect_run_verdict(&h.runner, h.carrier, 0), SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE);
        EXPECT_TRUE(control().stream_sync_timeouts.empty());
        ASSERT_EQ(simpler_collect_run_verdict(&h.runner, h.carrier, -1), SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING);
        ASSERT_EQ(control().stream_sync_timeouts.size(), 2u);

        h.domain.set_cqe(h.domain.row, 0, true);
        EXPECT_EQ(simpler_wait_run(&h.runner, h.carrier), 0);
        EXPECT_EQ(simpler_finalize_run(&h.runner, h.carrier), 0);
        EXPECT_EQ(h.runner.drain_calls, 1);
        EXPECT_EQ(control().stream_sync_timeouts.size(), 2u);
        EXPECT_EQ(std::count(control().downloads.begin(), control().downloads.end(), result.device_ptr), 0);
    });
}

TEST(HbgUrmaNativeRun, StreamVerdictRecoveryPersistsAcrossSecondZeroSync) {
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        h.runner.use_stream_fence_drain = true;
        auto &prepared = *h.carrier->active_execution->prepared;
        ASSERT_EQ(h.runner.prepare_result_cached(h.identity.pipeline_slot, h.identity.run_epoch), 0);
        const auto storage = h.runner.result_region(h.identity.pipeline_slot, h.identity.run_epoch);
        ASSERT_NE(storage.device_ptr, nullptr);
        int result_reads = 0;
        native_admission_transport::set_d2h_hook([&](const void *src, uint64_t) {
            if (src == storage.device_ptr) ++result_reads;
            return 0;
        });
        control().stream_query_rc = 507018;
        control().stream_sync_rc = 507018;
        ASSERT_EQ(h.runner.wait_run_fence(prepared, /*read_diagnostics=*/false), 507018);
        ASSERT_FALSE(prepared.physical_complete);
        EXPECT_EQ(result_reads, 0);

        control().stream_query_rc = 0;
        control().stream_sync_rc = 0;
        control().stream_sync_timeouts.clear();
        h.domain.set_cqe(h.domain.row, 0, true);
        EXPECT_EQ(simpler_wait_run(&h.runner, h.carrier), 507018);
        EXPECT_TRUE(prepared.physical_complete);
        EXPECT_EQ(control().stream_sync_timeouts.size(), 2u);
        EXPECT_EQ(result_reads, 1);
        EXPECT_EQ(simpler_finalize_run(&h.runner, h.carrier), 507018);
        EXPECT_EQ(result_reads, 1);
        EXPECT_EQ(h.runner.drain_calls, 1);
        EXPECT_EQ(h.runner.recovery_calls, 1);
        EXPECT_EQ(h.runner.recovery_rc, 507018);
        native_admission_transport::set_d2h_hook({});
    });
}

TEST(HbgUrmaNativeRun, ZeroBudgetFiniteWaitSkipsD2HAndSync) {
    expect_harness_exit(false, UrmaFault::Finish, [](HostReceiptHarness &h) {
        h.inject_sync_only_stream_error(507018, 5000);
        control().observed_streams.clear();
        control().stream_sync_timeouts.clear();
        control().d2h_calls = 0;
        EXPECT_EQ(simpler_collect_run_verdict(&h.runner, h.carrier, 0), SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE);
        EXPECT_EQ(control().d2h_calls, 0u);
        EXPECT_TRUE(control().observed_streams.empty());
        EXPECT_TRUE(control().stream_sync_timeouts.empty());
        EXPECT_FALSE(h.run.wait_until(ChipRun::Clock::now()));
        EXPECT_EQ(control().d2h_calls, 0u);
        EXPECT_TRUE(control().observed_streams.empty());
        EXPECT_TRUE(control().stream_sync_timeouts.empty());
        EXPECT_EQ(h.runner.drain_calls, 0);
        EXPECT_FALSE(h.run.done());
        EXPECT_FALSE(h.lane.poisoned());
    });
}

TEST(HbgUrmaNativeRun, ShortFiniteWaitUsesCallerBudgetWithoutPoisoning) {
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        h.runner.status = 0;
        h.runner.use_base_nonblocking_query = true;
        h.runner.complete_cqe_on_drain = false;
        h.mark_chip_stopped();
        h.runner.set_stream_wait_budget(5000);
        control().observed_streams.clear();
        control().stream_sync_timeouts.clear();
        control().d2h_calls = 0;
        control().stream_sync_rc = ACL_ERROR_RT_STREAM_SYNC_TIMEOUT;

        std::promise<void> sync_entered;
        auto sync_entered_future = sync_entered.get_future();
        std::promise<void> release_sync;
        auto release_sync_future = release_sync.get_future().share();
        bool entered_signaled = false;
        control().stream_sync_hook = [&] {
            if (!entered_signaled) {
                entered_signaled = true;
                sync_entered.set_value();
                release_sync_future.wait();
            }
        };
        std::atomic<bool> wait_result{true};
        std::thread waiter([&] {
            wait_result.store(h.run.wait_until(ChipRun::Clock::now() + std::chrono::milliseconds(30)));
        });
        sync_entered_future.wait();
        // Proves lane_->mu is unlocked while aclrtSynchronizeStreamWithTimeout blocks,
        // and a second short waiter returns within its own budget WHILE the latch stays closed.
        EXPECT_FALSE(h.lane.poisoned());
        EXPECT_FALSE(h.run.error_finish_deferred());
        EXPECT_FALSE(h.run.done());
        EXPECT_EQ(control().d2h_calls, 0u);
        ChipRun second_handle = h.run;
        std::atomic<bool> second_result{true};
        std::thread second_waiter([&] {
            second_result.store(second_handle.wait_until(ChipRun::Clock::now() + std::chrono::milliseconds(20)));
        });
        second_waiter.join();
        EXPECT_FALSE(second_result.load());
        EXPECT_EQ(control().d2h_calls, 0u);
        release_sync.set_value();
        waiter.join();

        EXPECT_FALSE(wait_result.load());
        EXPECT_EQ(control().d2h_calls, 0u);
        ASSERT_FALSE(control().stream_sync_timeouts.empty());
        for (const int32_t timeout : control().stream_sync_timeouts) {
            EXPECT_GT(timeout, 0);
            EXPECT_LE(timeout, 35);
        }
        EXPECT_EQ(h.runner.drain_calls, 0);
        EXPECT_FALSE(h.run.done());
        EXPECT_FALSE(h.lane.poisoned());
        EXPECT_FALSE(h.carrier->active_execution->prepared->stream_verdict_settled());

        control().stream_sync_hook = {};
        control().stream_sync_rc = 0;
        h.domain.set_cqe(h.domain.row, 0, true);
        EXPECT_TRUE(h.run.wait_until(ChipRun::Clock::now() + std::chrono::seconds(2)));
        EXPECT_EQ(h.domain.released, 1);
    });
}

TEST(HbgUrmaNativeRun, FiniteWaitChargesDeviceBindingToCallerDeadline) {
    using namespace std::chrono_literals;
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        h.mark_chip_stopped();
        h.runner.set_stream_wait_budget(5000);
        auto &sdk = control();
        sdk.stream_sync_timeouts.clear();
        sdk.observed_streams.clear();
        constexpr auto budget = 30ms;
        std::promise<void> bind_entered, resume_bind;
        auto entered = bind_entered.get_future();
        auto gate = resume_bind.get_future();
        sdk.attach_hook = [&] {
            bind_entered.set_value();
            gate.wait();
        };
        auto verdict = std::async(std::launch::async, [&] {
            return simpler_collect_run_verdict(&h.runner, h.carrier, budget.count());
        });
        auto unblock = RAIIScopeGuard([&] {
            resume_bind.set_value();
        });
        ASSERT_EQ(entered.wait_for(2s), std::future_status::ready);
        const auto expired = ChipRun::Clock::now() + budget;
        std::this_thread::sleep_until(expired);
        EXPECT_GE(ChipRun::Clock::now(), expired);
        resume_bind.set_value();
        unblock.dismiss();
        EXPECT_EQ(verdict.get(), SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE);
        sdk.attach_hook = {};
        EXPECT_TRUE(sdk.observed_streams.empty());
        EXPECT_TRUE(sdk.stream_sync_timeouts.empty());
        EXPECT_FALSE(h.carrier->verdict.stream_settled);
        EXPECT_FALSE(h.carrier->execution_drain_finished);
        EXPECT_EQ(h.carrier->verdict.code, 0);
        EXPECT_EQ(h.domain.released, 0);

        h.domain.set_cqe(h.domain.row, 0, true);
        EXPECT_TRUE(h.run.wait_until(ChipRun::Clock::now() + 2s));
        EXPECT_EQ(sdk.stream_sync_timeouts.size(), 2u);
        EXPECT_EQ(h.domain.released, 1);
    });
}

TEST(HbgUrmaNativeRun, StreamWaitBudgetsApplyPerSdkCall) {
    using namespace std::chrono_literals;
    struct Case {
        const char *name;
        int runtime_ms;
        int caller_ms;
        std::chrono::milliseconds pause;
        int second_sdk_rc;
        int expected_rc;
        bool second_call;
        bool clipped;
    };
    for (const auto &c : {
             Case{"runtime", 25, -1, 50ms, 507018, 507018, true, false},
             Case{"caller expired", 1000, 200, 250ms, 0, SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE, false, false},
             Case{
                 "caller clips second", 2000, 3000, 1100ms, ACL_ERROR_RT_STREAM_SYNC_TIMEOUT,
                 SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE, true, true
             },
             Case{
                 "runtime expires", 100, 3000, 0ms, ACL_ERROR_RT_STREAM_SYNC_TIMEOUT, ACL_ERROR_RT_STREAM_SYNC_TIMEOUT,
                 true, false
             },
         }) {
        SCOPED_TRACE(c.name);
        expect_harness_exit(false, UrmaFault::HostReceipt, [&](HostReceiptHarness &h) {
            h.mark_chip_stopped();
            h.runner.set_stream_wait_budget(c.runtime_ms);
            const auto &streams = h.carrier->active_execution->prepared->streams;
            auto &sdk = control();
            sdk.stream_sync_timeouts.clear();
            sdk.observed_streams.clear();
            std::promise<void> cpu_entered, resume;
            auto entered = cpu_entered.get_future();
            auto gate = resume.get_future();
            sdk.stream_sync_hook = [&] {
                if (sdk.stream_sync_timeouts.size() == 1) {
                    cpu_entered.set_value();
                    gate.wait();
                } else {
                    sdk.stream_sync_rc = c.second_sdk_rc;
                }
            };
            auto probe = std::async(std::launch::async, [&] {
                return simpler_collect_run_verdict(&h.runner, h.carrier, c.caller_ms);
            });
            auto unblock = RAIIScopeGuard([&] {
                resume.set_value();
            });
            ASSERT_EQ(entered.wait_for(2s), std::future_status::ready);
            const auto resume_after = ChipRun::Clock::now() + c.pause;
            std::this_thread::sleep_until(resume_after);
            EXPECT_GE(ChipRun::Clock::now(), resume_after);
            resume.set_value();
            unblock.dismiss();
            EXPECT_EQ(probe.get(), c.expected_rc);
            ASSERT_EQ(sdk.stream_sync_timeouts.size(), c.second_call ? 2u : 1u);
            EXPECT_EQ(sdk.observed_streams.front(), streams.aicpu);
            EXPECT_GT(sdk.stream_sync_timeouts[0], 0);
            if (c.caller_ms < 0 || c.caller_ms >= c.runtime_ms) EXPECT_EQ(sdk.stream_sync_timeouts[0], c.runtime_ms);
            else EXPECT_LE(sdk.stream_sync_timeouts[0], c.caller_ms);
            if (c.second_call) {
                EXPECT_EQ(sdk.observed_streams.back(), streams.aicore);
                EXPECT_GT(sdk.stream_sync_timeouts[1], 0);
                if (c.clipped) EXPECT_LE(sdk.stream_sync_timeouts[1], c.caller_ms - c.pause.count());
                else EXPECT_EQ(sdk.stream_sync_timeouts[1], c.runtime_ms);
            }
            sdk.stream_sync_hook = {};
            if (c.expected_rc == SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE) {
                EXPECT_EQ(h.carrier->verdict.code, 0);
                EXPECT_EQ(h.domain.released, 0);
                h.domain.set_cqe(h.domain.row, 0, true);
                sdk.stream_sync_rc = 0;
                ASSERT_TRUE(h.run.wait_until(ChipRun::Clock::now() + 2s));
                EXPECT_EQ(h.domain.released, 1);
            }
        });
    }
}

TEST(HbgUrmaNativeRun, DirectFiniteWaitCatchesPostStopStreamFault) {
    expect_harness_exit(false, UrmaFault::Finish, [](HostReceiptHarness &h) {
        h.runner.status = 507018;
        h.runner.use_base_nonblocking_query = true;
        h.runner.complete_cqe_on_drain = false;
        h.carrier->active_execution->prepared->physical_complete = false;
        h.runner.set_stream_wait_budget(5000);
        control().stream_sync_rc = 507018;
        int polls_seen = 0;
        h.runner.on_poll_execution = [&] {
            if (++polls_seen >= 3) {
                h.mark_chip_stopped();
            }
        };
        try {
            (void)h.run.wait_until(ChipRun::Clock::now() + std::chrono::seconds(2));
            ADD_FAILURE() << "expected direct finite wait to surface 507018 once chip stops";
        } catch (const std::runtime_error &err) {
            EXPECT_NE(std::string(err.what()).find("507018"), std::string::npos);
        }
        EXPECT_GE(polls_seen, 3);
        EXPECT_TRUE(h.run.error_finish_deferred());
        EXPECT_EQ(h.domain.released, 0);
        h.runner.on_poll_execution = nullptr;
        h.domain.set_cqe(h.domain.row, 0, true);
        control().stream_sync_rc = 0;
        EXPECT_THROW(h.lane.close(), std::runtime_error);
        EXPECT_EQ(h.domain.released, 1);
    });
}

TEST(HbgUrmaNativeRun, ConcurrentRetirementDuringUnlockedVerdictProbe) {
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        h.runner.status = 0;
        h.runner.use_base_nonblocking_query = true;
        h.runner.complete_cqe_on_drain = false;
        h.mark_chip_stopped();
        h.runner.set_stream_wait_budget(5000);
        control().stream_sync_rc = 0;

        std::promise<void> probe_entered;
        auto probe_entered_future = probe_entered.get_future();
        std::promise<void> release_probe;
        auto release_probe_future = release_probe.get_future().share();
        bool hooked_once = false;
        h.lane.set_verdict_probe_hook_for_test([&] {
            if (!hooked_once) {
                hooked_once = true;
                probe_entered.set_value();
                release_probe_future.wait();
            }
        });

        ChipRun probing_handle = h.run;
        std::atomic<bool> probe_threw{false};
        std::atomic<bool> probe_completed{false};
        std::thread prober([&] {
            try {
                probe_completed.store(probing_handle.wait_until(ChipRun::Clock::now() + std::chrono::seconds(5)));
            } catch (...) {
                probe_threw.store(true);
            }
        });

        EXPECT_EQ(probe_entered_future.wait_for(std::chrono::seconds(5)), std::future_status::ready);
        h.domain.set_cqe(h.domain.row, 0, true);
        std::promise<void> joined_probe;
        auto joined = joined_probe.get_future();
        ChipRunLaneTestPeer::set_parked_wait_hook(h.lane, [&] {
            joined_probe.set_value();
        });
        bool join_completed = false;
        std::thread joiner([&] {
            EXPECT_NO_THROW(join_completed = h.run.wait_until(ChipRun::Deadline::max()));
        });
        EXPECT_EQ(joined.wait_for(std::chrono::seconds(5)), std::future_status::ready);
        release_probe.set_value();
        prober.join();
        joiner.join();
        EXPECT_TRUE(join_completed);

        h.lane.set_verdict_probe_hook_for_test(nullptr);
        EXPECT_FALSE(probe_threw.load());
        EXPECT_TRUE(probe_completed.load());
        EXPECT_FALSE(h.lane.poisoned());
        EXPECT_EQ(h.domain.released, 1);
    });
}

TEST(HbgUrmaNativeRun, OwnedAbortBeforeChipStopReachesFiniteWaitOnFirstPoll) {
    expect_a5_lane_run([](ProductionA5TestRunner &runner, ChipRunLane &, ChipRun &run,
                          OnboardNativeRunContext &carrier) {
        runner.poll_boundaries = true;
        auto &prepared = *carrier.active_execution->prepared;
        ASSERT_NO_FATAL_FAILURE(CalendarFaultTestPeer::bind(runner, prepared));
        control().events_complete = false;
        ASSERT_NO_FATAL_FAILURE(
            CalendarFaultTestPeer::abort_matched_run(runner, prepared, ACL_ERROR_RT_AICPU_EXCEPTION)
        );
        ASSERT_FALSE(prepared.physical_complete);
        const int polls_before_wait = runner.poll_calls;
        const auto syncs = control().stream_sync_timeouts.size();
        const auto reads = control().d2h_calls;
        int binds = 0;
        int queries = 0;
        control().set_context_hook = [&](void *) {
            ++binds;
            return 0;
        };
        control().stream_query_hook = [&](void *) {
            ++queries;
            return 0;
        };
        for (int i = 0; i < 2; ++i) {
            SimplerNativeRunState sampled{};
            ASSERT_EQ(simpler_inspect_run_state(&runner, &carrier, &sampled), 0);
            EXPECT_EQ(sampled.verdict_origin, SIMPLER_RUN_VERDICT_EXECUTION_STREAM);
            EXPECT_EQ(sampled.verdict_code, ACL_ERROR_RT_AICPU_EXCEPTION);
            EXPECT_TRUE(sampled.stream_settled);
            EXPECT_FALSE(sampled.chip_stopped);
            EXPECT_FALSE(sampled.last_use_proved);
        }
        EXPECT_FALSE(prepared.stream_verdict_settled());
        EXPECT_EQ(carrier.verdict.origin, VerdictOrigin::None);
        EXPECT_EQ(carrier.verdict.code, 0);
        EXPECT_FALSE(carrier.verdict.stream_settled);
        EXPECT_EQ(binds, 0);
        EXPECT_EQ(queries, 0);
        EXPECT_EQ(control().stream_sync_timeouts.size(), syncs);
        EXPECT_EQ(control().d2h_calls, reads);
        EXPECT_EQ(runner.poll_calls, polls_before_wait);
        control().set_context_hook = {};
        control().stream_query_hook = {};
        expect_throws_runtime_error(
            [&] {
                (void)run.wait_until(ChipRun::Clock::now() + std::chrono::seconds(2));
            },
            "507018", true, "-1000"
        );
        EXPECT_EQ(runner.poll_calls, polls_before_wait + 1);
        SimplerNativeRunState snapshot{};
        ASSERT_EQ(simpler_inspect_run_state(&runner, &carrier, &snapshot), 0);
        EXPECT_EQ(snapshot.verdict_origin, SIMPLER_RUN_VERDICT_EXECUTION_STREAM);
        EXPECT_EQ(snapshot.verdict_code, ACL_ERROR_RT_AICPU_EXCEPTION);
        EXPECT_FALSE(snapshot.chip_stopped);
        EXPECT_FALSE(snapshot.last_use_proved);
    });
}

TEST(HbgUrmaNativeRun, RetiredDiagnosticsAwaitTheStreamVerdictUnderTheCallerBudget) {
    for (const int stream_rc : {0, 507018}) {
        expect_a5_lane_run(
            [&](ProductionA5TestRunner &runner, ChipRunLane &, ChipRun &run, OnboardNativeRunContext &carrier) {
                constexpr int diagnostic_rc = -74;
                runner.diagnostic_error = diagnostic_rc;
                runner.poll_complete = true;
                ASSERT_TRUE(carrier.active_execution->prepared->dfx.dump_args_enabled());
                ASSERT_EQ(simpler_poll_run(&runner, &carrier), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
                SimplerNativeRunState snapshot{};
                ASSERT_EQ(simpler_inspect_run_state(&runner, &carrier, &snapshot), 0);
                ASSERT_EQ(snapshot.verdict_origin, SIMPLER_RUN_VERDICT_DIAGNOSTICS);
                ASSERT_EQ(snapshot.verdict_code, diagnostic_rc);
                ASSERT_FALSE(snapshot.stream_settled);
                ASSERT_TRUE(snapshot.last_use_proved);
                control().stream_sync_timeouts.clear();
                control().stream_sync_rc = ACL_ERROR_RT_STREAM_SYNC_TIMEOUT;
                EXPECT_EQ(simpler_collect_run_verdict(&runner, &carrier, 1), SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE);
                ASSERT_EQ(simpler_inspect_run_state(&runner, &carrier, &snapshot), 0);
                EXPECT_FALSE(snapshot.stream_settled);
                EXPECT_EQ(snapshot.verdict_code, diagnostic_rc);
                control().stream_sync_timeouts.clear();
                control().stream_sync_rc = stream_rc;
                expect_throws_runtime_error(
                    [&] {
                        (void)run.wait_until(ChipRun::Clock::now() + std::chrono::seconds(2));
                    },
                    std::to_string(stream_rc != 0 ? stream_rc : diagnostic_rc), true
                );
                EXPECT_EQ(control().stream_sync_timeouts.size(), stream_rc != 0 ? 1u : 2u);
            },
            true
        );
    }
}

TEST(HbgUrmaNativeRun, RetriedFinalizerCapsStreamWaitAfterLastUseProof) {
    using Clock = std::chrono::steady_clock;
    const auto deadline_after = [](std::chrono::milliseconds budget) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>((Clock::now() + budget).time_since_epoch()).count();
    };
    for (const int stream_rc : {0, ACL_ERROR_RT_AICPU_EXCEPTION}) {
        expect_a5_lane_run([&](ProductionA5TestRunner &runner, ChipRunLane &, ChipRun &,
                               OnboardNativeRunContext &carrier) {
            runner.poll_complete = true;
            ASSERT_EQ(simpler_poll_run(&runner, &carrier), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
            SimplerNativeRunState snapshot{};
            ASSERT_EQ(simpler_inspect_run_state(&runner, &carrier, &snapshot), 0);
            ASSERT_TRUE(snapshot.last_use_proved);
            ASSERT_FALSE(snapshot.stream_settled);

            control().stream_sync_timeouts.clear();
            control().stream_sync_rc = ACL_ERROR_RT_STREAM_SYNC_TIMEOUT;
            const auto timeout = std::chrono::milliseconds(100);
            const int pending = simpler_retry_finalize_run(&runner, &carrier, deadline_after(timeout));
            EXPECT_EQ(control().stream_sync_timeouts.size(), 1u);
            for (const int observed_ms : control().stream_sync_timeouts) {
                EXPECT_GT(observed_ms, 0);
                EXPECT_LE(observed_ms, timeout.count());
            }
            ASSERT_EQ(pending, SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE);
            ASSERT_EQ(simpler_inspect_run_state(&runner, &carrier, &snapshot), 0);
            EXPECT_TRUE(snapshot.last_use_proved);
            EXPECT_FALSE(snapshot.stream_settled);

            control().stream_sync_rc = stream_rc;
            EXPECT_EQ(simpler_retry_finalize_run(&runner, &carrier, deadline_after(timeout)), stream_rc);
            EXPECT_EQ(simpler_inspect_run_state(&runner, &carrier, &snapshot), PTO_RUNTIME_ERR_INVALID_STATE);
        });
    }
}

TEST(HbgUrmaNativeRun, OwnedDeviceBindRefusalLeavesOrdinaryAndCooperativeProgressRetryable) {
    for (bool cooperative : {false, true}) {
        expect_a5_lane_run([&](ProductionA5TestRunner &runner, ChipRunLane &lane, ChipRun &run,
                               OnboardNativeRunContext &carrier) {
            ASSERT_NO_FATAL_FAILURE(CalendarFaultTestPeer::bind(runner, *carrier.active_execution->prepared));
            int bind_calls = 0;
            int bind_rc = 107002;
            control().set_context_hook = [&](void *context) {
                EXPECT_NE(context, nullptr);
                ++bind_calls;
                return bind_rc;
            };
            EXPECT_THROW(
                (void)(cooperative ? run.progress_observation_nonblocking() : run.done_nonblocking()),
                ExecutionContextRefused
            );
            EXPECT_EQ(bind_calls, 1);
            EXPECT_FALSE(lane.poisoned());
            SimplerNativeRunState snapshot{};
            ASSERT_EQ(simpler_inspect_run_state(&runner, &carrier, &snapshot), 0);
            EXPECT_EQ(snapshot.context_refusal_code, 107002);
            EXPECT_EQ(snapshot.verdict_code, 0);
            EXPECT_FALSE(snapshot.last_use_proved);
            ASSERT_EQ(simpler_inspect_run_state(&runner, &carrier, &snapshot), 0);
            EXPECT_EQ(snapshot.context_refusal_code, 107002);
            bind_rc = 0;
            ASSERT_EQ(simpler_collect_run_verdict(&runner, &carrier, 0), SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE);
            ASSERT_EQ(simpler_inspect_run_state(&runner, &carrier, &snapshot), 0);
            EXPECT_EQ(snapshot.context_refusal_code, 0);
            runner.poll_complete = true;
            EXPECT_TRUE(run.wait_until(ChipRun::Deadline::max()));
            EXPECT_FALSE(lane.poisoned());
            control().set_context_hook = {};
        });
    }
}

TEST(HbgUrmaNativeRun, CooperativeCalendarWaitDefersVerdictUntilRecoverySettles) {
    expect_production_runner_exit([](ProductionA5TestRunner &runner, A5CallStorage &call,
                                     OnboardNativeRunContext *carrier) {
        DeviceFaultMonitor monitor({});
        auto &prepared = *carrier->active_execution->prepared;
        ASSERT_NO_FATAL_FAILURE(CalendarFaultTestPeer::bind(runner, prepared));
        ASSERT_NO_FATAL_FAILURE(CalendarFaultTestPeer::arm_for_observation(runner, prepared, monitor));
        control().events_complete = false;
        control().event_wait_rc = ACL_ERROR_RT_AICPU_EXCEPTION;

        int complete = -1;
        EXPECT_EQ(simpler_progress_run_observation(&runner, call.storage, &complete), 0);
        EXPECT_EQ(complete, 0);
        SimplerNativeRunState snapshot{};
        ASSERT_EQ(simpler_inspect_run_state(&runner, call.storage, &snapshot), 0);
        EXPECT_EQ(snapshot.verdict_code, 0);
        EXPECT_FALSE(snapshot.chip_stopped);

        EXPECT_TRUE(CalendarFaultTestPeer::retire_watch(runner, prepared));
        EXPECT_EQ(simpler_progress_run_observation(&runner, call.storage, &complete), ACL_ERROR_RT_AICPU_EXCEPTION);
        EXPECT_EQ(complete, 0);
        ASSERT_EQ(simpler_inspect_run_state(&runner, call.storage, &snapshot), 0);
        EXPECT_EQ(snapshot.verdict_origin, SIMPLER_RUN_VERDICT_EXECUTION_STREAM);
        EXPECT_EQ(snapshot.verdict_code, ACL_ERROR_RT_AICPU_EXCEPTION);
        EXPECT_FALSE(snapshot.chip_stopped);
    });
}

TEST(HbgUrmaNativeRun, A5CalendarBoundaryFailureRecordsSdkVerdictWithoutProvingStop) {
    expect_production_runner_exit([](ProductionA5TestRunner &runner, A5CallStorage &call,
                                     OnboardNativeRunContext *carrier) {
        auto &active = *carrier->active_execution;
        auto &prepared = *active.prepared;
        ASSERT_NO_FATAL_FAILURE(CalendarFaultTestPeer::bind(runner, prepared));
        prepared.aicpu_fault_watch = true;
        control().events_complete = false;
        constexpr int boundary_error = 507046;
        control().event_wait_rc = boundary_error;
        ASSERT_EQ(runner.wait_execution_proofs(active), boundary_error);
        EXPECT_EQ(prepared.stream_verdict_code(), boundary_error);
        ASSERT_NO_FATAL_FAILURE(
            CalendarFaultTestPeer::abort_matched_run(runner, prepared, ACL_ERROR_RT_AICPU_EXCEPTION)
        );
        SimplerNativeRunState snapshot{};
        ASSERT_EQ(simpler_inspect_run_state(&runner, call.storage, &snapshot), 0);
        EXPECT_EQ(snapshot.verdict_code, boundary_error);
        EXPECT_FALSE(prepared.physical_complete);
        EXPECT_EQ(runner.query_execution_error_nonblocking(active), boundary_error);
        runner.poll_complete = true;
        ASSERT_EQ(runner.retire_completed_execution(active), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
        EXPECT_EQ(simpler_finalize_run(&runner, call.storage), boundary_error);
    });
}

TEST(HbgUrmaNativeRun, A5DeviceRunnerRetainsStreamVerdictAcrossRetirement) {
    expect_production_runner_exit([](ProductionA5TestRunner &runner, A5CallStorage &call,
                                     OnboardNativeRunContext *carrier) {
        auto &active = *carrier->active_execution;
        active.prepared->physical_complete = true;

        // The query on the retained stream pair supplies the SDK error for recovery.
        control().stream_query_rc = 507018;
        EXPECT_EQ(simpler_collect_run_verdict(&runner, call.storage, 0), 507018);
        EXPECT_EQ(active.prepared->stream_verdict_code(), 507018);

        control().stream_query_rc = 0;
        control().stream_sync_rc = 0;
        control().device_sync_calls = 0;
        EXPECT_EQ(simpler_finalize_run(&runner, call.storage), 507018);
        EXPECT_EQ(control().device_sync_calls, 1u);
        EXPECT_FALSE(runner.can_accept_run());
    });
    expect_production_runner_exit([](ProductionA5TestRunner &runner, A5CallStorage &call,
                                     OnboardNativeRunContext *carrier) {
        ASSERT_TRUE(carrier->host_api.urma.domains.empty());
        ASSERT_FALSE(carrier->execution_retired);
        carrier->active_execution->prepared->physical_complete = true;

        control().stream_query_rc = 0;
        control().stream_sync_rc = 0;
        EXPECT_EQ(simpler_collect_run_verdict(&runner, call.storage, -1), SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE);
        EXPECT_TRUE(carrier->verdict.stream_settled);
        EXPECT_FALSE(carrier->execution_drain_finished);
        EXPECT_FALSE(carrier->execution_retired);

        runner.poll_complete = true;
        EXPECT_EQ(simpler_poll_run(&runner, call.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
        EXPECT_TRUE(carrier->execution_retired);
        EXPECT_FALSE(carrier->execution_drain_finished);
        EXPECT_FALSE(carrier->needs_execution_drain());
        EXPECT_EQ(simpler_collect_run_verdict(&runner, call.storage, 0), 0);
        EXPECT_EQ(simpler_finalize_run(&runner, call.storage), 0);
    });
}

TEST(HbgUrmaNativeRun, LateCqeDeliversHostOutputUsingTheEarlierStreamVerdict) {
    using namespace std::chrono_literals;
    expect_harness_exit(false, UrmaFault::HostReceipt, {.host_output = true}, [](HostReceiptHarness &h) {
        const auto sentinel = h.host_sentinel;
        ASSERT_NO_FATAL_FAILURE(h.seed_host_output(0x22));
        h.mark_chip_stopped();
        h.runner.set_stream_wait_budget(5000);
        ASSERT_EQ(h.runner.prepare_result_cached(h.identity.pipeline_slot, h.identity.run_epoch), 0);
        const auto result = h.runner.result_region(h.identity.pipeline_slot, h.identity.run_epoch);
        ASSERT_NE(result.device_ptr, nullptr);
        control().stream_sync_timeouts.clear();
        control().downloads.clear();
        native_admission_transport::set_d2h_hook([&](const void *src, uint64_t) {
            return src == result.device_ptr ? 207001 : 0;
        });
        auto clear_hook = RAIIScopeGuard([] {
            native_admission_transport::set_d2h_hook({});
        });

        ASSERT_FALSE(h.run.wait_until(ChipRun::Clock::now() + 50ms));
        EXPECT_TRUE(h.carrier->verdict.stream_settled);
        EXPECT_EQ(control().stream_sync_timeouts.size(), 2u);
        EXPECT_EQ(h.domain.released, 0);
        EXPECT_EQ(h.host_sentinel, sentinel);

        h.domain.set_cqe(h.domain.row, 0, true);
        ASSERT_TRUE(h.run.wait_until(ChipRun::Clock::now() + 2s));
        EXPECT_EQ(control().stream_sync_timeouts.size(), 2u);
        EXPECT_EQ(std::count(control().downloads.begin(), control().downloads.end(), result.device_ptr), 0);
        EXPECT_EQ(h.host_sentinel, (std::array<uint8_t, 4>{0x22, 0x22, 0x22, 0x22}));
        EXPECT_TRUE(h.run.wait_until(ChipRun::Deadline::max()));
        EXPECT_EQ(h.domain.released, 1);
        EXPECT_TRUE(h.worker.native_runs_.empty());
        EXPECT_NO_THROW(h.worker.free(h.runner.operand));
    });
}

TEST(HbgUrmaNativeRun, FinalizeRetryEnforcesChipStoppedWhenDrainFinishedAndPreservesUrmaFailure) {
    using namespace std::chrono_literals;
    // Part 1: execution_drain_finished == true with !chip_stopped() never probes streams or queues.
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        h.carrier->execution_drain_finished = true;
        h.carrier->active_execution->prepared->physical_complete = false;
        h.carrier->last_use_proved = false;
        h.carrier->verdict = {};
        control().observed_streams.clear();
        const int before_checks = h.domain.drain_checks;
        const auto deadline_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>((ChipRun::Clock::now() + 500ms).time_since_epoch())
                .count();
        EXPECT_EQ(simpler_retry_finalize_run(&h.runner, h.carrier, deadline_ns), SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE);
        EXPECT_TRUE(control().observed_streams.empty());
        EXPECT_EQ(h.domain.drain_checks, before_checks);

        // When a terminal drain error already exists, retry preserves that verdict code.
        h.carrier->verdict.record_error(-1005, VerdictOrigin::Diagnostics);
        EXPECT_EQ(simpler_retry_finalize_run(&h.runner, h.carrier, deadline_ns), -1005);
        EXPECT_TRUE(control().observed_streams.empty());
        EXPECT_EQ(h.domain.drain_checks, before_checks);
    });

    // Part 2: UrmaScanState::FAILED on retry deadline preserves SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED.
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        h.mark_chip_stopped();
        h.carrier->verdict.record_stream_clean();
        h.domain.set_cqe(h.domain.row, 0, true, 1);
        const auto deadline_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>((ChipRun::Clock::now() + 500ms).time_since_epoch())
                .count();
        EXPECT_EQ(simpler_retry_finalize_run(&h.runner, h.carrier, deadline_ns), SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED);
        EXPECT_EQ(h.carrier->verdict.code, SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED);
    });
}

TEST(HbgUrmaNativeRun, FinalizeRetryHonorsCallerDeadlineForCallerSubmittedStream) {
    using namespace std::chrono_literals;
    EXPECT_EXIT(
        ([] {
            FaultDomain domain;
            FaultRunner runner(domain, false, UrmaFault::HostReceipt);
            ChipWorker worker;
            configure_onboard_worker(worker, runner);
            runner.urma_comm_context()->handle = &domain;
            ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_KERNEL), 0);
            ASSERT_EQ(runner.kernel_execution_state().initialize(0, make_onboard_kernel_context_ops()), 0);
            ASSERT_EQ(runner.warm_capture_result_caches(), 0);
            ASSERT_EQ(runner.kernel_execution_state().mark_ready_enqueued(), 0);
            runner.operand = worker.malloc(16);

            ChipStorageTaskArgs args;
            ChipTensor tensor;
            const uint32_t shape[]{16};
            tensor.init_external(
                reinterpret_cast<void *>(runner.operand), 16, shape, 1, DataType::UINT8, AddressSpace::DEVICE
            );
            args.add_tensor(tensor);
            args.add_scalar(domain.addr());
            CallConfig config{};
            configure_test_rings(config);
            NativeRunDescriptor descriptor{};
            descriptor.run_id = 1;
            descriptor.generation = 1;
            descriptor.dispatch_id = 1;
            descriptor.run_epoch = 1;
            void *const runtime = worker.runtime_bufs_[0].data();
            ASSERT_EQ(simpler_prepare_caller_run(&runner, runtime, 1, &args, &config, &descriptor), 0);
            int caller_stream_token = 0;
            ASSERT_EQ(simpler_submit_run_on_stream(&runner, runtime, &caller_stream_token), 0);
            auto *const carrier = static_cast<OnboardNativeRunContext *>(runtime);
            ASSERT_TRUE(carrier->caller_owns_submission);

            runner.set_stream_wait_budget(5000);
            auto &sdk = control();
            sdk.stream_sync_timeouts.clear();
            sdk.stream_sync_rc = ACL_ERROR_RT_STREAM_SYNC_TIMEOUT;
            const auto deadline_ns =
                std::chrono::duration_cast<std::chrono::nanoseconds>((ChipRun::Clock::now() + 120ms).time_since_epoch())
                    .count();
            EXPECT_EQ(simpler_retry_finalize_run(&runner, carrier, deadline_ns), SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE);
            ASSERT_EQ(sdk.stream_sync_timeouts.size(), 1u);
            EXPECT_GT(sdk.stream_sync_timeouts[0], 0);
            EXPECT_LE(sdk.stream_sync_timeouts[0], 120);
            EXPECT_FALSE(carrier->execution_drain_finished);

            sdk.stream_sync_rc = 0;
            domain.set_cqe(domain.row, 0, true);
            EXPECT_EQ(simpler_finalize_run(&runner, carrier), 0);
            exit_with_test_result();
        })(),
        ::testing::ExitedWithCode(0), ""
    );
}

TEST(HbgUrmaNativeRun, CollectVerdictClampsLargeTimeoutWithoutInt32Overflow) {
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        h.mark_chip_stopped();
        h.runner.set_stream_wait_budget(-1);
        auto &sdk = control();
        sdk.stream_sync_timeouts.clear();
        sdk.stream_sync_rc = 0;
        const auto huge_deadline = ChipRun::Clock::now() + std::chrono::hours(24LL * 365 * 200);
        EXPECT_EQ(h.worker.collect_native_run_verdict(h.token, huge_deadline), NativeRunVerdictProbe::DrainPending);
        ASSERT_EQ(sdk.stream_sync_timeouts.size(), 2u);
        EXPECT_EQ(sdk.stream_sync_timeouts[0], std::numeric_limits<int>::max());
        EXPECT_EQ(sdk.stream_sync_timeouts[1], std::numeric_limits<int>::max());
    });
}

}  // namespace
}  // namespace native_admission_test
