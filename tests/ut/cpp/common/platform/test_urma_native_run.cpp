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

namespace native_admission_test {
namespace {

TEST(HbgUrmaNativeRun, StoppedScanRejectsRowsOutsideItsBoundStorage) {
    FaultDomain domain;
    UrmaQueueDrainProgress progress;
    auto &owner = domain.row_owners[FaultDomain::row];
    owner.value = UrmaRowOwner::inspecting;
    const auto check = [&](const UrmaRunBinding &binding) {
        return simpler::urma::check_urma_queues(QueueMemory{true}, binding, &progress, UrmaWait::poll());
    };

    auto short_binding = domain.binding;
    --short_binding.rows_per_peer;
    EXPECT_EQ(check(short_binding), UrmaScanState::FAILED);
    EXPECT_EQ(owner.value, UrmaRowOwner::inspecting);

    const auto cq_address = domain.info.scqPtr;
    domain.info.scqPtr = domain.binding.workspace + domain.binding.workspace_bytes;
    EXPECT_EQ(check(domain.binding), UrmaScanState::FAILED);
    EXPECT_EQ(owner.value, UrmaRowOwner::inspecting);

    domain.info.scqPtr = cq_address;
    EXPECT_EQ(check(domain.binding), UrmaScanState::READY);
    EXPECT_EQ(owner.value, 0U);
}

TEST(HbgUrmaNativeRun, ShortWaitResumesAtTheFirstPendingDomain) {
    struct Domain {
        UrmaScanState state;
        int checks = 0;
    };
    const auto first = std::make_shared<Domain>(Domain{UrmaScanState::READY});
    const auto second = std::make_shared<Domain>(Domain{UrmaScanState::PENDING});
    UrmaRunLease run;
    for (const auto &domain : {first, second})
        run.domains.push_back(
            {{}, domain, domain, [](void *value, UrmaQueueDrainProgress &, UrmaWait, const UrmaLaunchPermission &) {
                 auto &domain = *static_cast<Domain *>(value);
                 ++domain.checks;
                 return domain.state;
             }}
        );
    EXPECT_EQ(run.check_stopped_queues_once(UrmaWait::for_ms(40)), UrmaScanState::PENDING);
    second->state = UrmaScanState::READY;
    EXPECT_EQ(run.check_stopped_queues_once(UrmaWait::for_ms(40)), UrmaScanState::READY);
    EXPECT_EQ(first->checks, 1);
    EXPECT_EQ(second->checks, 2);
}

TEST(HbgUrmaNativeRun, OneShotWaitsOrFinalizesLateCompletion) {
    for (const int check : {1, 2, 3, 5}) {
        FaultDomain domain;
        FaultRunner runner(domain, false, UrmaFault::HostReceipt);
        runner.set_stream_wait_budget(250);
        runner.urma_comm_context()->handle = &domain;
        domain.complete_on_check = check;
        EXPECT_EQ(one_shot(runner, domain, 1), 0);
        EXPECT_EQ(domain.drain_checks, check);
        EXPECT_EQ(domain.released, 1);
        EXPECT_FALSE(domain.queue_active);
    }
    for (int copy_rc : {0, 207001}) {
        FaultDomain domain;
        FaultRunner runner(domain, false, UrmaFault::HostReceipt);
        runner.urma_comm_context()->handle = &domain;
        runner.set_stream_wait_budget(25);
        domain.block_first_check = true;
        domain.complete_on_check = 2;
        runner.output_copy_error = copy_rc;
        EXPECT_EQ(one_shot(runner, domain, 1), copy_rc);
        EXPECT_GE(
            domain.first_drain_deadline_ticks,
            (runner.chip_stopped_at + std::chrono::milliseconds(25)).time_since_epoch().count()
        );
        control().copy_rc = 0;
        control().copy_error_bytes = 0;
        EXPECT_EQ(domain.drain_checks, 2);
        EXPECT_EQ(domain.released, 1);
        EXPECT_FALSE(domain.queue_active);
    }
}

TEST(HbgUrmaNativeRun, StoppedPublisherReleasesRowForNextGetAndPut) {
    for (auto fault : {UrmaFault::StopAfterCqTail, UrmaFault::StopBeforeUnlock}) {
        for (bool put : {false, true}) {
            FaultDomain domain;
            {
                FaultRunner runner(domain, !put, fault);
                runner.urma_comm_context()->handle = &domain;
                EXPECT_EQ(one_shot(runner, domain, 1), runtime_status_from_error_code(SIMPLER_ERROR_SCHEDULER_TIMEOUT));
            }
            EXPECT_EQ(domain.done_count, 0u);
            EXPECT_EQ(domain.row_owners[domain.row].value, 0u);
            EXPECT_EQ(domain.cq_doorbell[domain.row], 1u);
            EXPECT_EQ(domain.sq_tail[domain.row], 1u);
            EXPECT_EQ(domain.released, 1);
            FaultRunner successor(domain, put, UrmaFault::Complete);
            successor.urma_comm_context()->handle = &domain;
            EXPECT_EQ(one_shot(successor, domain, 2), 0);
            EXPECT_EQ(domain.done_count, 1u);
            EXPECT_EQ(domain.sq_tail[domain.row], 2u);
            EXPECT_EQ(domain.cq_tail[domain.row], 2u);
            EXPECT_EQ(domain.cq_doorbell[domain.row], 2u);
            EXPECT_EQ(domain.released, 2);
        }
    }
}

TEST(HbgUrmaNativeRun, CommunicatorLookupIsPerContextAndDetachesBeforeDestroy) {
    FaultDomain first, second;
    FaultRunner left(first, false, UrmaFault::HostReceipt), right(second, false, UrmaFault::HostReceipt);
    first.complete_on_check = second.complete_on_check = 1;
    left.urma_comm_context()->handle = &first;
    right.urma_comm_context()->handle = &second;
    {
        Attempt foreign(left, 0, 1);
        foreign.args.add_scalar(second.addr());
        ASSERT_EQ(foreign.prepare(), 0);
        const auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(foreign.storage);
        EXPECT_TRUE(state->host_api.urma.domains.empty());
        EXPECT_EQ(simpler_finalize_run(&left, foreign.storage), 0);
    }
    EXPECT_EQ(second.acquired, 0);
    EXPECT_EQ(one_shot(right, second, 2), 0);
    left.urma_comm_context()->handle = nullptr;
    left.urma_comm_context()->handle = &first;
    EXPECT_EQ(one_shot(left, first, 3), 0);
    EXPECT_EQ(first.released, 1);
    EXPECT_EQ(second.released, 1);
}

TEST(HbgUrmaNativeRun, SuccessfulChipWaitRetriesThePendingGet) {
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        h.runner.set_stream_wait_budget(3);
        h.domain.check_allocation_failures = 2;
        const auto trace_start = h.carrier->runner_trace_start_ns;
        ASSERT_NE(trace_start, 0u);
        for (int retry = 0; retry < 2; ++retry) {
            const auto start = UrmaWait::Clock::now();
            EXPECT_EQ(simpler_wait_run(&h.runner, h.carrier), SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE);
            EXPECT_GE(UrmaWait::Clock::now() - start, std::chrono::milliseconds(3));
            EXPECT_EQ(h.carrier->runner_trace_start_ns, trace_start);
            EXPECT_FALSE(h.carrier->last_use_proved);
            EXPECT_EQ(simpler_finalize_run(&h.runner, h.carrier), SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE);
            EXPECT_EQ(h.domain.check_allocation_failures, 0);
            EXPECT_EQ(simpler_poll_run(&h.runner, h.carrier), SIMPLER_NATIVE_RUN_POLL_NOT_READY);
            EXPECT_EQ(h.carrier->verdict.code, 0);
            EXPECT_TRUE(h.domain.queue_active);
            EXPECT_THROW(h.worker.free(h.runner.operand), std::runtime_error);
        }
        h.runner.set_stream_wait_budget(250);
        h.domain.complete_on_check = h.domain.drain_checks + 3;
        EXPECT_EQ(simpler_wait_run(&h.runner, h.carrier), 0);
        EXPECT_EQ(h.domain.drain_checks, h.domain.complete_on_check);
        EXPECT_TRUE(h.carrier->last_use_proved);
        EXPECT_EQ(h.carrier->runner_trace_start_ns, 0u);
        expect_clean_host_receipt_completion(h);
    });
}

TEST(HbgUrmaNativeRun, PhysicalWaitLateGetAndTimeoutRetry) {
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        // The mock chip has stopped, and its GET is still in flight.
        h.mark_chip_stopped();
        h.domain.complete_on_check = 3;
        expect_clean_host_receipt_completion(h);
        EXPECT_EQ(h.domain.drain_checks, h.domain.complete_on_check);
    });
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        // The mock chip has stopped, and its GET is still in flight.
        h.mark_chip_stopped();
        h.runner.set_stream_wait_budget(3);
        EXPECT_EQ(simpler_wait_run_completion(&h.runner, h.carrier), SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING);
        const auto checks = h.domain.drain_checks;
        h.worker.observe_native_ccu_producers();
        EXPECT_TRUE(h.worker.native_runs_.at(h.token.run_epoch)->producer_stop_confirmed);
        EXPECT_EQ(h.domain.drain_checks, checks);
        EXPECT_TRUE(h.domain.queue_active);
        EXPECT_THROW(h.run.wait_until(ChipRun::Deadline::max()), NativeRunWaitIncomplete);
        EXPECT_FALSE(h.lane.poisoned());
        EXPECT_GT(h.domain.drain_checks, 0);
        EXPECT_EQ(h.carrier->verdict.code, 0);
        EXPECT_EQ(h.domain.released, 0);
        EXPECT_TRUE(h.domain.queue_active);
        EXPECT_THROW(h.worker.free(h.runner.operand), std::runtime_error);
        h.domain.set_cqe(h.domain.row, 0, true);
        expect_clean_host_receipt_completion(h, 0);
        EXPECT_FALSE(control().observed_streams.empty());
    });
}

TEST(HbgUrmaNativeRun, SingleWaitAdmitsTheNextSubmissionAfterLateGet) {
    HarnessOptions options;
    options.chip_stops_after_post = true;
    options.submit_mode = SubmitMode::Direct;
    expect_harness_exit(false, UrmaFault::HostReceipt, options, [](HostReceiptHarness &h) {
        h.runner.set_stream_wait_budget(300);
        h.domain.complete_on_check = 512;
        // This lane has one slot. Submitting its next GET waits for the first
        // GET's late CQE and reuses the same queue without another observer.
        EXPECT_NO_THROW({
            auto next = h.lane.submit(1, h.args, h.config);
            EXPECT_TRUE(next.launched());
            EXPECT_EQ(h.domain.drain_checks, h.domain.complete_on_check);
            EXPECT_EQ(h.domain.acquired, 2);
            EXPECT_EQ(h.domain.sq_tail[h.domain.row], 1u);
            EXPECT_EQ(h.domain.sq[h.domain.row].submittedWqeCount, 2u);
            h.domain.set_cqe(h.domain.row, 1, true);
            EXPECT_TRUE(next.wait_until(ChipRun::Deadline::max()));
            EXPECT_TRUE(h.run.done());
            EXPECT_EQ(h.domain.sq_tail[h.domain.row], 2u);
            EXPECT_FALSE(h.domain.queue_active);
            // The first run has retired its queue. Waiting on its handle also releases the result storage.
            EXPECT_TRUE(h.run.wait_until(ChipRun::Deadline::max()));
            EXPECT_EQ(h.domain.released, 2);
            EXPECT_FALSE(h.lane.poisoned());
            h.worker.free(h.runner.operand);
        });
    });
}

TEST(HbgUrmaNativeRun, ObserverFailureRetainsOrReleasesByCompletion) {
    struct Case {
        bool put;
        UrmaFault fault;
        bool late_completion;
    };
    for (const auto &c : {
             Case{false, UrmaFault::Finish, true},
             Case{true, UrmaFault::BadCqe, false},
             Case{false, UrmaFault::Timeout, false},
             Case{true, UrmaFault::Timeout, true},
         }) {
        SCOPED_TRACE(static_cast<int>(c.fault));
        expect_observer_failure(c.put, c.fault, c.late_completion);
    }
}

TEST(HbgUrmaNativeRun, SyncOnlyStreamErrorWithPendingCqeSurfacesAcrossEntries) {
    for (const UrmaFault fault : {UrmaFault::Finish, UrmaFault::Timeout}) {
        SCOPED_TRACE(static_cast<int>(fault));
        expect_harness_exit(false, fault, [&](HostReceiptHarness &h) {
            h.inject_sync_only_stream_error(fault == UrmaFault::Finish ? 507018 : h.runner.status);
            for (int retry = 0; retry < 2; ++retry) {
                EXPECT_EQ(simpler_wait_run_completion(&h.runner, h.carrier), SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING);
                EXPECT_FALSE(h.carrier->last_use_proved);
                EXPECT_EQ(h.domain.released, 0);
                EXPECT_TRUE(h.domain.queue_active);
                EXPECT_THROW(h.worker.free(h.runner.operand), std::runtime_error);
            }
            for (int retry = 0; retry < 2; ++retry) {
                EXPECT_EQ(simpler_collect_run_verdict(&h.runner, h.carrier, -1), h.runner.status);
                EXPECT_FALSE(h.carrier->last_use_proved);
                EXPECT_EQ(h.domain.released, 0);
                EXPECT_TRUE(h.domain.queue_active);
            }
            for (int retry = 0; retry < 2; ++retry) {
                expect_throws_runtime_error(
                    [&] {
                        (void)h.run.wait_until(ChipRun::Deadline::max());
                    },
                    std::to_string(h.runner.status), true
                );
            }
            EXPECT_FALSE(h.carrier->last_use_proved);
            EXPECT_EQ(h.domain.released, 0);
            EXPECT_THROW(h.worker.free(h.runner.operand), std::runtime_error);
        });
    }
    expect_harness_exit(false, UrmaFault::Finish, [](HostReceiptHarness &h) {
        h.inject_sync_only_stream_error(507018);
        h.observe_until_urma_timeout();
        EXPECT_FALSE(h.run.done());
        EXPECT_TRUE(h.run.verdict_probe_pending());
        EXPECT_TRUE(h.run.probe_stopped_verdict());
        EXPECT_TRUE(h.run.done());
        EXPECT_TRUE(h.lane.poisoned());
        EXPECT_EQ(h.runner.drain_calls, 0);
        EXPECT_EQ(h.domain.released, 0);
        EXPECT_TRUE(h.domain.queue_active);
        EXPECT_TRUE(h.carrier->urma_timeout_logged);
        for (int retry = 0; retry < 2; ++retry) {
            expect_throws_runtime_error(
                [&] {
                    (void)h.run.wait_until(ChipRun::Deadline::max());
                },
                "507018", true
            );
        }
        EXPECT_EQ(h.runner.drain_calls, 1);
        EXPECT_THROW(h.worker.free(h.runner.operand), std::runtime_error);
    });
    expect_harness_exit(false, UrmaFault::Finish, [](HostReceiptHarness &h) {
        h.inject_sync_only_stream_error(507018);
        expect_throws_runtime_error(
            [&] {
                (void)h.run.wait_until(ChipRun::Clock::now() + std::chrono::milliseconds(50));
            },
            "507018"
        );
        EXPECT_TRUE(h.lane.poisoned());
        EXPECT_EQ(h.runner.drain_calls, 0);
        EXPECT_EQ(h.domain.released, 0);
        EXPECT_FALSE(control().observed_streams.empty());
    });
    expect_harness_exit(false, UrmaFault::Finish, [](HostReceiptHarness &h) {
        h.inject_sync_only_stream_error(507018);
        expect_throws_runtime_error(
            [&] {
                h.lane.close(true);
            },
            "507018", true
        );
        EXPECT_EQ(h.runner.drain_calls, 1);
    });
}

TEST(HbgUrmaNativeRun, FailedCqeReportsItsRowOnceAndRetainsOwnership) {
    FaultDomain domain;
    FaultRunner runner(domain, false, UrmaFault::HostReceipt);
    runner.set_stream_wait_budget(100);
    runner.urma_comm_context()->handle = &domain;
    Attempt call(runner, 0, 1);
    runner.operand = reinterpret_cast<uint64_t>(call.bytes.data());
    call.args.add_scalar(domain.addr());
    ASSERT_EQ(call.prepare(), 0);
    ASSERT_EQ(simpler_launch_run(&runner, call.storage), 0);
    auto &state = *static_cast<OnboardNativeRunContext *>(call.storage);
    state.active_execution->prepared->physical_complete = true;
    int complete = 0;
    EXPECT_EQ(simpler_progress_run_observation(&runner, call.storage, &complete), 0);
    EXPECT_EQ(complete, 0);
    const auto checks = domain.drain_checks;
    const auto failed_row = domain.row + 1;
    domain.sq_head[failed_row] = 1;
    domain.sq[failed_row].submittedWqeCount = 1;
    domain.set_cqe(failed_row, 0, true, 1);
    domain.set_cqe(domain.row, 0, true);

    testing::internal::CaptureStderr();
    EXPECT_EQ(simpler_progress_run_observation(&runner, call.storage, &complete), SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED);
    EXPECT_EQ(complete, 0);
    EXPECT_EQ(domain.drain_checks, checks + 1);
    EXPECT_FALSE(state.execution_drain_finished);
    EXPECT_EQ(simpler_collect_run_verdict(&runner, call.storage, 0), SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED);
    domain.set_cqe(failed_row, 0, false);
    EXPECT_EQ(simpler_wait_run_completion(&runner, call.storage), SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED);
    EXPECT_EQ(simpler_wait_run(&runner, call.storage), SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED);
    EXPECT_EQ(simpler_finalize_run(&runner, call.storage), SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED);
    const auto log = testing::internal::GetCapturedStderr();
    const std::string reason = "reason=cqe-inspect-failed";
    const auto first = log.find(reason);
    EXPECT_NE(first, std::string::npos) << log;
    EXPECT_EQ(first, log.rfind(reason)) << log;
    EXPECT_NE(log.find("scan_err=0"), std::string::npos) << log;
    EXPECT_NE(log.find("domain=0 row=5 sq_head=1 sq_tail=0 submitted_cqe=1 cq_tail=0"), std::string::npos) << log;
    EXPECT_NE(log.find("owner=0x0"), std::string::npos) << log;
    EXPECT_EQ(domain.cq_tail[domain.row], 1u);
    EXPECT_EQ(domain.cq_tail[failed_row], 0u);
    EXPECT_TRUE(domain.queue_active);
    EXPECT_EQ(domain.released, 0);
    EXPECT_EQ(runner.reservations(), 1u);

    domain.set_cqe(failed_row, 0, true);
    EXPECT_EQ(simpler_finalize_run(&runner, call.storage), SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED);
    EXPECT_FALSE(domain.queue_active);
    EXPECT_EQ(domain.released, 1);
}

TEST(HbgUrmaNativeRun, ExhaustedScanAllocationReportsNativeStatusWithoutStaleRow) {
    const auto raw_error = "scan_err=" + std::to_string(ENOMEM) + " \\(no row snapshot\\)";
    expect_harness_exit(
        false, UrmaFault::HostReceipt, {},
        [](HostReceiptHarness &h) {
            h.mark_chip_stopped();
            int complete = 0;
            EXPECT_EQ(simpler_progress_run_observation(&h.runner, h.carrier, &complete), 0);
            ASSERT_TRUE(h.carrier->host_api.urma.last_pending_snapshot().has_value());
            h.domain.check_allocation_failures = 3;
            for (unsigned transient = 0; transient < 2; ++transient) {
                EXPECT_EQ(simpler_progress_run_observation(&h.runner, h.carrier, &complete), 0);
                EXPECT_EQ(complete, 0);
            }
            EXPECT_EQ(
                simpler_progress_run_observation(&h.runner, h.carrier, &complete), SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED
            );
            EXPECT_EQ(h.carrier->host_api.urma.last_scan_error(), ENOMEM);
            EXPECT_FALSE(h.carrier->host_api.urma.last_pending_snapshot().has_value());
            EXPECT_EQ(complete, 0);
            EXPECT_TRUE(h.domain.queue_active);
            EXPECT_THROW(h.worker.free(h.runner.operand), std::runtime_error);
        },
        raw_error.c_str()
    );
}

TEST(HbgUrmaNativeRun, BadCqeSurfacesSpecificErrorAcrossEntries) {
    for (const bool nonblocking : {false, true}) {
        SCOPED_TRACE(nonblocking);
        expect_harness_exit(true, UrmaFault::BadCqe, [&](HostReceiptHarness &h) {
            h.mark_chip_stopped();
            h.runner.stream_verdict_ready = nonblocking;
            h.runner.use_stream_fence_drain = true;
            control().stream_sync_rc = h.runner.status;
            h.domain.set_cqe(h.domain.row, 0, true, 1);
            EXPECT_TRUE(h.run.progress_observation());
            expect_bad_cqe_specific_error_retained(h);
        });
    }
    for (const auto mode : {SubmitMode::CallerStream, SubmitMode::FrameworkObserverStream}) {
        HarnessOptions options;
        options.kernel_caller_stream = true;
        options.submit_mode = mode;
        expect_harness_exit(true, UrmaFault::BadCqe, options, [mode](HostReceiptHarness &h) {
            EXPECT_TRUE(h.carrier->framework_transfer_eligible);
            EXPECT_FALSE(h.run.done());
            h.runner.stream_verdict_ready = false;
            h.runner.inject_bad_cqe_on_wait_proofs = true;
            h.runner.use_stream_fence_drain = true;
            control().stream_sync_rc = h.runner.status;
            if (mode == SubmitMode::FrameworkObserverStream) {
                expect_throws_runtime_error(
                    [&] {
                        (void)h.run.retire_framework(true, ChipRun::Deadline::max());
                    },
                    std::to_string(SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED), true
                );
                EXPECT_EQ(h.runner.drain_calls, 0);
                EXPECT_TRUE(h.lane.poisoned());
            }
            expect_bad_cqe_specific_error_retained(h);
        });
    }
}

TEST(HbgUrmaNativeRun, LateCqeDuringOrAfterErrorFinalizerReclaimsCallerBufferOnce) {
    expect_harness_exit(false, UrmaFault::Finish, [](HostReceiptHarness &h) {
        expect_late_cqe_error_finalizer_reclaimed(h);
    });
    HarnessOptions options;
    options.host_output = true;
    expect_harness_exit(false, UrmaFault::Finish, options, [](HostReceiptHarness &h) {
        EXPECT_EQ(h.runner.prepare_result_cached(0, 99), 0);
        EXPECT_EQ(h.runner.prepare_result_cached(0, h.identity.run_epoch), 0);
        EXPECT_EQ(h.runner.release_device_run_result(0, 99, true), 0);
        void *const result_ptr = h.runner.result_region(0, h.identity.run_epoch).device_ptr;
        EXPECT_NE(result_ptr, nullptr);
        EXPECT_NE(h.runner.idle_result_ptr(), nullptr);
        control().selected_free = result_ptr;
        control().selected_free_rc = -77;
        expect_late_cqe_error_finalizer_reclaimed(h, [&] {
            EXPECT_EQ(control().selected_free_attempts, 1u);
            const auto result_snap = h.runner.result_region(0, h.identity.run_epoch);
            EXPECT_TRUE(result_snap.found);
            EXPECT_EQ(result_snap.device_ptr, result_ptr);
            EXPECT_EQ(result_snap.release_error, -77);
            EXPECT_EQ(h.host_sentinel, (std::array<uint8_t, 4>{{0xAA, 0xBB, 0xCC, 0xDD}}));
        });
    });
    expect_harness_exit(false, UrmaFault::Finish, [](HostReceiptHarness &h) {
        h.inject_sync_only_stream_error(507018);
        expect_throws_runtime_error(
            [&] {
                (void)h.run.wait_until(ChipRun::Deadline::max());
            },
            "507018"
        );
        EXPECT_EQ(h.runner.drain_calls, 1);
        EXPECT_EQ(h.worker.native_runs_.size(), 1u);
        EXPECT_EQ(h.runner.caller_buffer_retained_count(), 1u);
        EXPECT_THROW(h.worker.free(h.runner.operand), std::runtime_error);
        h.domain.set_cqe(h.domain.row, 0, true);
        expect_throws_runtime_error(
            [&] {
                (void)h.run.wait_until(ChipRun::Deadline::max());
            },
            "507018"
        );
        EXPECT_TRUE(h.worker.native_runs_.empty());
        EXPECT_EQ(h.domain.released, 1);
        EXPECT_EQ(h.runner.caller_buffer_retained_count(), 0u);
        auto &transport = control();
        transport.selected_free_attempts = 0;
        transport.selected_free = reinterpret_cast<void *>(h.runner.operand);
        EXPECT_NO_THROW(h.worker.free(h.runner.operand));
        EXPECT_EQ(transport.selected_free_attempts, 1u);
    });
}

TEST(HbgUrmaNativeRun, ScanFailureSurvivesRepeatedBindingErrorWithoutStreamObservation) {
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        h.mark_chip_stopped();
        h.domain.set_cqe(h.domain.row, 0, true, 1);
        ASSERT_TRUE(h.run.progress_observation_nonblocking());
        ASSERT_EQ(h.carrier->verdict.origin, VerdictOrigin::OffchipEngine);
        ASSERT_EQ(h.carrier->verdict.code, SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED);
        auto &sdk = control();
        sdk.stream_sync_timeouts.clear();
        int failed_binds = 0;
        sdk.attach_hook = [&] {
            ++failed_binds;
        };
        sdk.attach_rc = 107002;
        EXPECT_EQ(simpler_wait_run(&h.runner, h.carrier), 107002);
        EXPECT_EQ(simpler_finalize_run(&h.runner, h.carrier), 107002);
        EXPECT_THROW((void)h.run.wait_until(ChipRun::Deadline::max()), ExecutionContextRefused);
        EXPECT_GE(failed_binds, 2);
        SimplerNativeRunState snapshot{};
        ASSERT_EQ(simpler_inspect_run_state(&h.runner, h.carrier, &snapshot), 0);
        EXPECT_EQ(snapshot.context_refusal_code, 107002);
        EXPECT_EQ(snapshot.verdict_origin, SIMPLER_RUN_VERDICT_OFFCHIP_ENGINE);
        EXPECT_EQ(snapshot.verdict_code, SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED);
        EXPECT_TRUE(sdk.stream_sync_timeouts.empty());
        EXPECT_EQ(h.runner.drain_calls, 0);
        EXPECT_EQ(h.domain.released, 0);
        sdk.attach_rc = 0;
        sdk.attach_hook = {};
        ASSERT_FALSE(h.carrier->execution_drain_finished);
        h.inject_sync_only_stream_error(507018);
        h.runner.use_stream_fence_drain = true;
        expect_throws_runtime_error(
            [&] {
                (void)h.run.wait_until(ChipRun::Deadline::max());
            },
            "507018", true, "107002"
        );
        EXPECT_EQ(h.runner.drain_calls, 1);
        EXPECT_FALSE(sdk.stream_sync_timeouts.empty());
    });
}

TEST(HbgUrmaNativeRun, ScannerFailureBeforeStreamErrorPreservesExecutionError) {
    expect_harness_exit(
        false, UrmaFault::Finish, {},
        [](HostReceiptHarness &h) {
            h.inject_sync_only_stream_error(507018, -1);
            h.runner.use_stream_fence_drain = true;
            struct FailingScan final : UrmaStoppedQueueScan {
                UrmaScanState
                check_once(const std::vector<UrmaDomainLease> &, UrmaWait, const UrmaLaunchPermission &) override {
                    return UrmaScanState::FAILED;
                }
                std::optional<UrmaPendingRowSnapshot> last_pending_snapshot() const override {
                    return UrmaPendingRowSnapshot{true, 1, 7, 2, 1, 2, 1, 8, 8, 0, "cqe-inspect-failed"};
                }
                int last_error() const noexcept override { return -42; }
                void retire() override {}
            };
            h.carrier->host_api.urma.stopped_scan = std::make_shared<FailingScan>();
            expect_throws_runtime_error(
                [&] {
                    (void)h.run.wait_until(ChipRun::Deadline::max());
                },
                "507018", false, "-42"
            );
            EXPECT_EQ(h.runner.drain_calls, 1);
            EXPECT_FALSE(control().stream_sync_timeouts.empty());
        },
        "scan_err=-42 domain=1 row=7 sq_head=2 sq_tail=1 submitted_cqe=2 cq_tail=1.*reason=cqe-inspect-failed"
    );
}

TEST(HbgUrmaNativeRun, LateCqeRetirementKeepsTheFiniteStreamWaitRetryable) {
    using namespace std::chrono_literals;
    for (const int final_sdk_rc : {0, 507018}) {
        SCOPED_TRACE(final_sdk_rc);
        expect_harness_exit(false, UrmaFault::HostReceipt, {.host_output = true}, [&](HostReceiptHarness &h) {
            const auto sentinel = h.host_sentinel;
            ASSERT_NO_FATAL_FAILURE(h.seed_host_output(0x22));
            ASSERT_EQ(h.runner.prepare_result_cached(h.identity.pipeline_slot, h.identity.run_epoch), 0);
            const auto storage = h.runner.result_region(h.identity.pipeline_slot, h.identity.run_epoch);
            ASSERT_NE(storage.device_ptr, nullptr);
            h.mark_chip_stopped();
            h.runner.set_stream_wait_budget(5000);
            std::promise<void> allow_sync;
            auto gate = allow_sync.get_future().share();
            auto &sdk = control();
            sdk.downloads.clear();
            sdk.stream_sync_timeouts.clear();
            sdk.stream_sync_hook = [&] {
                const auto budget = std::chrono::milliseconds(sdk.stream_sync_timeouts.back());
                sdk.stream_sync_rc = gate.wait_for(budget) == std::future_status::ready ?
                                         final_sdk_rc :
                                         ACL_ERROR_RT_STREAM_SYNC_TIMEOUT;
            };
            ASSERT_FALSE(h.run.wait_until(ChipRun::Clock::now() + 40ms));
            h.domain.set_cqe(h.domain.row, 0, true);
            ASSERT_TRUE(h.run.progress_observation());
            ASSERT_TRUE(h.carrier->execution_retired);
            const auto syncs_before_retry = sdk.stream_sync_timeouts.size();
            ASSERT_FALSE(h.run.wait_until(ChipRun::Clock::now() + 40ms));
            ASSERT_GT(sdk.stream_sync_timeouts.size(), syncs_before_retry);
            for (const auto budget : sdk.stream_sync_timeouts) {
                EXPECT_GT(budget, 0);
                EXPECT_LE(budget, 40);
            }
            EXPECT_EQ(h.host_sentinel, sentinel);
            EXPECT_FALSE(h.lane.poisoned());
            EXPECT_EQ(h.domain.released, 0);
            EXPECT_EQ(std::count(sdk.downloads.begin(), sdk.downloads.end(), storage.device_ptr), 0);

            allow_sync.set_value();
            if (final_sdk_rc == 0) {
                EXPECT_TRUE(h.run.wait_until(ChipRun::Clock::now() + 2s));
                EXPECT_EQ(h.host_sentinel, (std::array<uint8_t, 4>{0x22, 0x22, 0x22, 0x22}));
            } else {
                expect_throws_runtime_error(
                    [&] {
                        (void)h.run.wait_until(ChipRun::Clock::now() + 2s);
                    },
                    "507018", true
                );
                expect_throws_runtime_error(
                    [&] {
                        h.lane.close();
                    },
                    "507018", true
                );
                EXPECT_EQ(h.host_sentinel, sentinel);
            }
            EXPECT_EQ(
                std::count(sdk.downloads.begin(), sdk.downloads.end(), storage.device_ptr), final_sdk_rc == 0 ? 0 : 1
            );
            EXPECT_EQ(h.domain.released, 1);
            EXPECT_TRUE(h.worker.native_runs_.empty());
        });
    }
}

TEST(HbgUrmaNativeRun, FiniteRetryReclaimsLocalUseButKeepsCollectivePoison) {
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        struct Attempts {
            int deferred = 0;
            int destroyed = 0;
            int cleanup_failed = 0;
        } attempts;
        h.worker.comm_defer_destroy_vote_fn_ = [](void *handle) -> int {
            ++static_cast<Attempts *>(handle)->deferred;
            return COMM_DOMAIN_ADMISSION_STOPPED;
        };
        h.worker.comm_destroy_fn_ = [](void *handle) {
            ++static_cast<Attempts *>(handle)->destroyed;
            return 0;
        };
        h.worker.comm_publish_cleanup_failure_fn_ = [](void *handle) {
            ++static_cast<Attempts *>(handle)->cleanup_failed;
        };
        const auto comm = reinterpret_cast<uint64_t>(&attempts);
        ASSERT_NE(h.worker.create_comm_session(&attempts, nullptr, false), nullptr);
        h.mark_chip_stopped();
        h.domain.set_cqe(h.domain.row, 0, true, 1);
        const auto wait = [&] {
            h.run.wait_until(ChipRun::Clock::now() + std::chrono::seconds(5));
        };
        const auto destroy = [&] {
            h.worker.comm_destroy(comm);
        };
        expect_throws_runtime_error(wait, "-1011", true);
        ASSERT_TRUE(h.lane.poisoned());
        ASSERT_TRUE(h.run.owner_recovery_required());
        expect_throws_runtime_error(destroy, "communication resource reclamation is unconfirmed");
        EXPECT_EQ(attempts.cleanup_failed, 1);

        h.domain.set_cqe(h.domain.row, 0, true);
        expect_throws_runtime_error(wait, "-1011", true);
        EXPECT_FALSE(h.run.owner_recovery_required());
        EXPECT_TRUE(h.worker.native_runs_.empty());
        EXPECT_NO_THROW(h.worker.free(h.runner.operand));
        EXPECT_EQ(h.domain.released, 1);
        EXPECT_TRUE(h.lane.poisoned());
        expect_throws_runtime_error(destroy, "communication resource reclamation is unconfirmed");
        EXPECT_EQ(attempts.cleanup_failed, 2);
        EXPECT_EQ(attempts.deferred, 0);
        EXPECT_EQ(attempts.destroyed, 0);
        EXPECT_NE(h.worker.find_comm_session(comm), nullptr);
    });
}

// A poll first collects the previous scan's PENDING receipt. A fresh poll
// starts another scan, but only a bounded observer can take its result in the
// same operation. No thread scheduling or sleeps are needed for the fixture.
struct PendingStoppedScan final : UrmaStoppedQueueScan {
    bool stale_pending{true};
    bool ready{false};
    bool retired{false};
    int started{0};
    std::optional<UrmaWait::Clock::time_point> deadline;
    bool expired{false};

    UrmaScanState
    check_once(const std::vector<UrmaDomainLease> &, UrmaWait mode, const UrmaLaunchPermission &) override {
        if (std::exchange(stale_pending, false)) return UrmaScanState::PENDING;
        ++started;
        if (!mode.blocking()) return UrmaScanState::PENDING;
        EXPECT_NE(mode.deadline, UrmaWait::Clock::time_point{});
        deadline = mode.deadline;
        if (ready) return UrmaScanState::READY;
        std::mutex mu;
        std::condition_variable changed;
        std::unique_lock lock(mu);
        changed.wait_until(lock, mode.deadline, [] {
            return false;
        });
        expired = mode.expired();
        return UrmaScanState::PENDING;
    }

    void retire() override { retired = true; }
};

static void expect_first_stopped_error(HostReceiptHarness &h, int code) {
    if (code == SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED) {
        h.mark_chip_stopped();
        h.domain.set_cqe(h.domain.row, 0, true, 1);
    } else {
        h.inject_sync_only_stream_error(code);
        h.runner.use_stream_fence_drain = true;
    }
    expect_throws_runtime_error(
        [&] {
            (void)h.run.wait_until(ChipRun::Clock::now() + std::chrono::seconds(5));
        },
        std::to_string(code), true
    );
    EXPECT_TRUE(h.run.owner_recovery_required());
}

TEST(HbgUrmaNativeRun, FiniteFailedRunRetryCollectsFreshStoppedScan) {
    for (int code : {507018, static_cast<int>(SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED)}) {
        for (bool cqe_ready : {true, false}) {
            SCOPED_TRACE(::testing::Message() << code << "/" << cqe_ready);
            expect_harness_exit(false, UrmaFault::HostReceipt, [&](HostReceiptHarness &h) {
                expect_first_stopped_error(h, code);
                auto scan = std::make_shared<PendingStoppedScan>();
                h.carrier->host_api.urma.stopped_scan = scan;
                scan->ready = cqe_ready;
                const auto budget =
                    ChipRun::Clock::now() + (cqe_ready ? std::chrono::seconds(5) : std::chrono::milliseconds(40));
                expect_throws_runtime_error(
                    [&] {
                        (void)h.run.wait_until(budget);
                    },
                    std::to_string(code), true
                );
                EXPECT_EQ(scan->deadline, budget);
                EXPECT_EQ(scan->started, 1);
                EXPECT_EQ(scan->expired, !cqe_ready);
                EXPECT_EQ(scan->retired, cqe_ready);
                EXPECT_EQ(h.run.owner_recovery_required(), !cqe_ready);
                EXPECT_EQ(h.worker.native_runs_.empty(), cqe_ready);
                EXPECT_EQ(h.domain.released, cqe_ready ? 1 : 0);
            });
        }
    }
}

TEST(HbgUrmaNativeRun, WorkerCloseReclaimsLocalUseButKeepsCollectivePoison) {
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        constexpr int code = SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED;
        expect_first_stopped_error(h, code);
        // Put the failed Run in terminal retention while the queue is still pending.
        expect_throws_runtime_error(
            [&] {
                (void)h.run.wait_until(ChipRun::Deadline::max());
            },
            std::to_string(code), true
        );
        auto scan = std::make_shared<PendingStoppedScan>();
        h.carrier->host_api.urma.stopped_scan = scan;
        scan->ready = true;
        int cleanup_failed = 0;
        h.worker.comm_destroy_fn_ = [](void *) {
            ADD_FAILURE() << "a poisoned non-CCU lane entered collective destruction";
            return 0;
        };
        h.worker.comm_publish_cleanup_failure_fn_ = [](void *handle) {
            ++*static_cast<int *>(handle);
        };
        ASSERT_NE(h.worker.create_comm_session(&cleanup_failed, nullptr, false), nullptr);
        const auto lane_error = h.worker.stop_and_cleanup_native_runs();
        ASSERT_NE(lane_error, nullptr);
        expect_throws_runtime_error(
            [&] {
                std::rethrow_exception(lane_error);
            },
            std::to_string(code), true
        );
        EXPECT_EQ(scan->started, 1);
        EXPECT_TRUE(scan->deadline.has_value());
        EXPECT_TRUE(scan->retired);
        EXPECT_TRUE(h.worker.native_runs_.empty());
        EXPECT_EQ(h.worker.unproven_native_run_count(), 0u);
        EXPECT_NO_THROW(h.worker.free(h.runner.operand));
        EXPECT_TRUE(h.worker.comm_reclamation_unconfirmed_);
        const auto comm = reinterpret_cast<uint64_t>(&cleanup_failed);
        expect_throws_runtime_error(
            [&] {
                h.worker.comm_destroy(comm);
            },
            "communication resource reclamation is unconfirmed"
        );
        EXPECT_EQ(cleanup_failed, 1);
        EXPECT_NE(h.worker.find_comm_session(comm), nullptr);
        EXPECT_EQ(h.domain.released, 1);
    });
}

TEST(HbgUrmaNativeRun, AbandonUnprovenNativeRunStorageSurvivesLowMemory) {
    expect_harness_exit(false, UrmaFault::Finish, [](HostReceiptHarness &h) {
        h.inject_sync_only_stream_error(507018);
        expect_throws_runtime_error(
            [&] {
                (void)h.run.wait_until(ChipRun::Deadline::max());
            },
            "507018"
        );
        ASSERT_EQ(h.worker.native_runs_.size(), 1u);
        ASSERT_NE(h.worker.native_runs_.begin()->second->attached_borrow_id, 0u);
        EXPECT_EQ(h.runner.caller_buffer_retained_count(), 1u);

        g_fail_host_allocations = true;
        const size_t abandoned = h.worker.abandon_unproven_native_run_storage();
        g_fail_host_allocations = false;
        EXPECT_EQ(abandoned, 1u);
        EXPECT_EQ(h.worker.native_runs_.begin()->second->attached_borrow_id, 0u);
        EXPECT_EQ(h.runner.caller_buffer_retained_count(), 1u);
        EXPECT_THROW(h.worker.free(h.runner.operand), std::runtime_error);
    });
}

TEST(HbgUrmaNativeRun, CallerDeviceBuffersRetentionAndOomFloorInvariants) {
    EXPECT_EXIT(
        ([] {
            {
                CallerDeviceBuffers table;
                void *const buf_a = reinterpret_cast<void *>(0x10000);
                void *const buf_b = reinterpret_cast<void *>(0x20000);
                void *const buf_c = reinterpret_cast<void *>(0x30000);
                table.record(buf_a, 64);
                table.record(buf_b, 64);
                table.record(buf_c, 64);
                const CallerDeviceBuffers::Span span_a{reinterpret_cast<uint64_t>(buf_a), 64};
                const CallerDeviceBuffers::Span span_b{reinterpret_cast<uint64_t>(buf_b), 64};
                const CallerDeviceBuffers::Span span_c{reinterpret_cast<uint64_t>(buf_c), 64};

                // Permanent keep=true cannot be cleared by a later keep=false.
                ASSERT_TRUE(table.borrow(1, &span_a, 1));
                table.release(1, true);
                table.release(1, false);
                EXPECT_TRUE(table.borrowed(buf_a));

                // Epoch-scoped retryable retention ignores empty duplicates, survives slot reuse, and frees once
                // proven.
                ASSERT_TRUE(table.borrow(2, &span_c, 1));
                table.retain_retryable(2, /*epoch=*/101);
                table.retain_retryable(2, /*epoch=*/101);
                EXPECT_EQ(table.retained_count(), 2u);
                EXPECT_TRUE(table.borrowed(buf_c));

                ASSERT_TRUE(table.borrow(2, &span_b, 1));
                ASSERT_TRUE(table.declare_writes(2, &span_b, 1));
                table.settle_retryable(2, /*epoch=*/101, /*proven_done=*/true);
                EXPECT_FALSE(table.borrowed(buf_c));
                EXPECT_TRUE(table.borrowed(buf_b));
                EXPECT_TRUE(table.written_by_other_run(99, span_b.addr, span_b.bytes));

                // Reusing the slot with a higher epoch retains and frees once settled.
                table.retain_retryable(2, /*epoch=*/102);
                EXPECT_TRUE(table.borrowed(buf_b));
                EXPECT_TRUE(table.written_by_other_run(99, span_b.addr, span_b.bytes));
                table.settle_retryable(2, /*epoch=*/102, /*proven_done=*/true);
                EXPECT_FALSE(table.borrowed(buf_b));
                EXPECT_FALSE(table.written_by_other_run(99, span_b.addr, span_b.bytes));

                // Stale-epoch retain while a live borrow/write exists fails closed rather than dropping it.
                ASSERT_TRUE(table.borrow(2, &span_b, 1));
                ASSERT_TRUE(table.declare_writes(2, &span_b, 1));
                table.retain_retryable(2, /*epoch=*/102);
                table.release(2, false);
                EXPECT_TRUE(table.borrowed(buf_b));
                EXPECT_TRUE(table.written_by_other_run(99, span_b.addr, span_b.bytes));

                // Unproven settlement permanently quarantines even if settled true afterwards.
                ASSERT_TRUE(table.borrow(3, &span_c, 1));
                table.retain_retryable(3, /*epoch=*/202);
                table.settle_retryable(3, /*epoch=*/202, /*proven_done=*/false);
                table.settle_retryable(3, /*epoch=*/202, /*proven_done=*/true);
                EXPECT_TRUE(table.borrowed(buf_c));
                table.release(3, false);
            }

            {
                CallerDeviceBuffers table;
                void *const buf_b = reinterpret_cast<void *>(0x40000);
                table.record(buf_b, 64);
                const CallerDeviceBuffers::Span span_b{reinterpret_cast<uint64_t>(buf_b), 64};

                // Settle empty epoch under OOM so floor blocks stale replay while concurrent admission fails cleanly.
                bool borrow_threw_bad_alloc = false;
                bool empty_borrow_threw_bad_alloc = false;
                g_fail_host_allocations = true;
                table.retain_retryable(2, /*epoch=*/101);
                table.settle_retryable(2, /*epoch=*/101, /*proven_done=*/true);
                table.settle_retryable(3, /*epoch=*/150, /*proven_done=*/true);
                try {
                    (void)table.borrow(4, &span_b, 1);
                } catch (const std::bad_alloc &) {
                    borrow_threw_bad_alloc = true;
                }
                try {
                    (void)table.borrow(5, nullptr, 0);
                } catch (const std::bad_alloc &) {
                    empty_borrow_threw_bad_alloc = true;
                }
                const bool writes_declared_under_oom = table.declare_writes(4, &span_b, 1);
                const bool empty_writes_declared_under_oom = table.declare_writes(5, nullptr, 0);
                g_fail_host_allocations = false;

                EXPECT_TRUE(borrow_threw_bad_alloc);
                EXPECT_TRUE(empty_borrow_threw_bad_alloc);
                EXPECT_FALSE(writes_declared_under_oom);
                EXPECT_FALSE(empty_writes_declared_under_oom);
                EXPECT_FALSE(table.borrowed(buf_b));
                EXPECT_FALSE(table.written_by_other_run(99, span_b.addr, span_b.bytes));

                // Empty retain below the OOM floor is a no-op; live borrows below the floor fail closed.
                table.retain_retryable(2, /*epoch=*/101);
                table.settle_retryable(2, /*epoch=*/101, /*proven_done=*/true);

                ASSERT_TRUE(table.borrow(2, &span_b, 1));
                ASSERT_TRUE(table.declare_writes(2, &span_b, 1));
                EXPECT_TRUE(table.borrowed(buf_b));
                EXPECT_TRUE(table.written_by_other_run(99, span_b.addr, span_b.bytes));

                table.retain_retryable(2, /*epoch=*/151);
                EXPECT_TRUE(table.borrowed(buf_b));
                EXPECT_TRUE(table.written_by_other_run(99, span_b.addr, span_b.bytes));
                table.settle_retryable(2, /*epoch=*/151, /*proven_done=*/true);
                EXPECT_FALSE(table.borrowed(buf_b));
                EXPECT_FALSE(table.written_by_other_run(99, span_b.addr, span_b.bytes));

                // Live borrow/write retained at an epoch <= last_retained_epoch_ fails closed.
                ASSERT_TRUE(table.borrow(2, &span_b, 1));
                ASSERT_TRUE(table.declare_writes(2, &span_b, 1));
                table.retain_retryable(2, /*epoch=*/150);
                table.settle_retryable(2, /*epoch=*/152, /*proven_done=*/true);
                EXPECT_TRUE(table.borrowed(buf_b));
                EXPECT_TRUE(table.written_by_other_run(99, span_b.addr, span_b.bytes));
            }
            exit_with_test_result();
        })(),
        ::testing::ExitedWithCode(0), ""
    );
}

TEST(HbgUrmaNativeRun, A5MatchedAbortUpgradesOnlyItsOwnStoppedEpoch) {
    expect_production_runner_exit([](ProductionA5TestRunner &runner, A5CallStorage &call,
                                     OnboardNativeRunContext *carrier) {
        auto &active = *carrier->active_execution;
        auto &prepared = *active.prepared;
        ASSERT_NO_FATAL_FAILURE(CalendarFaultTestPeer::bind(runner, prepared));
        prepared.physical_complete = true;
        bool probed = false;
        ASSERT_EQ(runner.observe_stopped_execution_verdict(active, std::nullopt, &probed), 0);
        ASSERT_TRUE(probed);
        ASSERT_TRUE(prepared.stream_verdict_settled());
        control().events_complete = false;
        ASSERT_NO_FATAL_FAILURE(
            CalendarFaultTestPeer::abort_matched_run(runner, prepared, ACL_ERROR_RT_AICPU_EXCEPTION)
        );
        EXPECT_EQ(runner.query_execution_error_nonblocking(active), ACL_ERROR_RT_AICPU_EXCEPTION);
        EXPECT_EQ(prepared.stream_verdict_code(), ACL_ERROR_RT_AICPU_EXCEPTION);
        EXPECT_EQ(prepared.record_stream_verdict(0), ACL_ERROR_RT_AICPU_EXCEPTION);
        EXPECT_EQ(prepared.record_stream_verdict(507046), ACL_ERROR_RT_AICPU_EXCEPTION);

        auto identity = prepared.identity;
        ++identity.run_epoch;
        auto other = std::make_unique<DeviceRunner::PreparedExecution>(
            identity, *prepared.runtime, prepared.config, prepared.pipeline_slot
        );
        other->streams = prepared.streams;
        other->physical_complete = true;
        DeviceRunner::ActiveExecution stopped(std::move(other), active.progress);
        EXPECT_FALSE(runner.published_stream_verdict(*stopped.prepared).has_value());
        probed = false;
        EXPECT_EQ(runner.observe_stopped_execution_verdict(stopped, std::nullopt, &probed), 0);
        EXPECT_TRUE(probed);
        EXPECT_EQ(stopped.prepared->stream_verdict_code(), 0);
        EXPECT_EQ(runner.published_stream_verdict(*stopped.prepared), std::optional<int>(0));
        EXPECT_EQ(simpler_finalize_run(&runner, call.storage), ACL_ERROR_RT_AICPU_EXCEPTION);
    });
}

TEST(HbgUrmaNativeRun, CheckedUrmaBindingsLayoutRejectsEveryOverflowBoundary) {
    using simpler::percounter::checked_urma_bindings_layout;
    constexpr uint64_t kAlign = alignof(UrmaRunBinding);
    constexpr uint64_t kMask = kAlign - 1;
    constexpr uint64_t kElemSize = sizeof(UrmaRunBinding);

    uint64_t bindings_offset = 123;
    uint64_t calendar_end = 456;
    EXPECT_EQ(checked_urma_bindings_layout(0, 1, nullptr, &calendar_end), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(checked_urma_bindings_layout(0, 1, &bindings_offset, nullptr), PTO_RUNTIME_ERR_INVALID_ARGUMENT);

    EXPECT_EQ(checked_urma_bindings_layout(77, 0, &bindings_offset, &calendar_end), 0);
    EXPECT_EQ(bindings_offset, 0u);
    EXPECT_EQ(calendar_end, 77u);
    EXPECT_EQ(checked_urma_bindings_layout(SIZE_MAX, 0, &bindings_offset, &calendar_end), 0);
    EXPECT_EQ(bindings_offset, 0u);
    EXPECT_EQ(calendar_end, static_cast<uint64_t>(SIZE_MAX));

    EXPECT_EQ(checked_urma_bindings_layout(1, 2, &bindings_offset, &calendar_end), 0);
    EXPECT_EQ(bindings_offset, kAlign);
    EXPECT_EQ(calendar_end, kAlign + 2 * kElemSize);

    EXPECT_EQ(checked_urma_bindings_layout(kAlign, 1, &bindings_offset, &calendar_end), 0);
    EXPECT_EQ(bindings_offset, kAlign);
    EXPECT_EQ(calendar_end, kAlign + kElemSize);

    // Alignment rounding overflow (`calendar_end > SIZE_MAX - mask`).
    EXPECT_EQ(
        checked_urma_bindings_layout(static_cast<uint64_t>(SIZE_MAX) - kMask + 1, 1, &bindings_offset, &calendar_end),
        PTO_RUNTIME_ERR_INTERNAL
    );
    EXPECT_EQ(
        checked_urma_bindings_layout(static_cast<uint64_t>(SIZE_MAX), 1, &bindings_offset, &calendar_end),
        PTO_RUNTIME_ERR_INTERNAL
    );

    // Domain count overflow (`domain_count > UINT32_MAX`).
    if constexpr (sizeof(size_t) > sizeof(uint32_t)) {
        EXPECT_EQ(
            checked_urma_bindings_layout(0, static_cast<size_t>(UINT32_MAX) + 1, &bindings_offset, &calendar_end),
            PTO_RUNTIME_ERR_INTERNAL
        );
        EXPECT_EQ(checked_urma_bindings_layout(0, static_cast<size_t>(UINT32_MAX), &bindings_offset, &calendar_end), 0);
        EXPECT_EQ(bindings_offset, 0u);
        EXPECT_EQ(calendar_end, static_cast<uint64_t>(UINT32_MAX) * kElemSize);
    }

    // Binding array size overflow (`domain_count > (SIZE_MAX - bindings_offset) / sizeof(UrmaRunBinding)`).
    EXPECT_EQ(
        checked_urma_bindings_layout(static_cast<uint64_t>(SIZE_MAX) - kMask, 1, &bindings_offset, &calendar_end),
        PTO_RUNTIME_ERR_INTERNAL
    );
    const uint64_t max_one_offset = (static_cast<uint64_t>(SIZE_MAX) - kElemSize) & ~kMask;
    EXPECT_EQ(checked_urma_bindings_layout(max_one_offset, 1, &bindings_offset, &calendar_end), 0);
    EXPECT_EQ(bindings_offset, max_one_offset);
    EXPECT_EQ(calendar_end, max_one_offset + kElemSize);
    EXPECT_EQ(
        checked_urma_bindings_layout(max_one_offset, 2, &bindings_offset, &calendar_end), PTO_RUNTIME_ERR_INTERNAL
    );
    EXPECT_EQ(
        checked_urma_bindings_layout(max_one_offset + 1, 1, &bindings_offset, &calendar_end), PTO_RUNTIME_ERR_INTERNAL
    );

    const uint64_t max_two_offset = (static_cast<uint64_t>(SIZE_MAX) - 2 * kElemSize) & ~kMask;
    EXPECT_EQ(checked_urma_bindings_layout(max_two_offset, 2, &bindings_offset, &calendar_end), 0);
    EXPECT_EQ(bindings_offset, max_two_offset);
    EXPECT_EQ(calendar_end, max_two_offset + 2 * kElemSize);
    EXPECT_EQ(
        checked_urma_bindings_layout(max_two_offset, 3, &bindings_offset, &calendar_end), PTO_RUNTIME_ERR_INTERNAL
    );
    EXPECT_EQ(
        checked_urma_bindings_layout(max_two_offset + 1, 2, &bindings_offset, &calendar_end), PTO_RUNTIME_ERR_INTERNAL
    );
}

TEST(HbgUrmaNativeRun, CallerDeviceBuffersOomFloorBlocksStaleEmptyEpochReplay) {
    EXPECT_EXIT(
        ([] {
            CallerDeviceBuffers table;
            void *const buf_b = reinterpret_cast<void *>(0x40000);
            table.record(buf_b, 64);
            const CallerDeviceBuffers::Span span_b{reinterpret_cast<uint64_t>(buf_b), 64};

            // Settle empty epoch A under OOM so inserting into last_retained_epoch_ fails,
            // and verify concurrent admission under OOM (including zero-span pre-allocation of
            // last_retained_epoch_) fails cleanly without committing.
            bool borrow_threw_bad_alloc = false;
            bool empty_borrow_threw_bad_alloc = false;
            g_fail_host_allocations = true;
            table.retain_retryable(2, /*epoch=*/101);
            table.settle_retryable(2, /*epoch=*/101, /*proven_done=*/true);
            table.settle_retryable(3, /*epoch=*/150, /*proven_done=*/true);
            try {
                (void)table.borrow(4, &span_b, 1);
            } catch (const std::bad_alloc &) {
                borrow_threw_bad_alloc = true;
            }
            try {
                (void)table.borrow(5, nullptr, 0);
            } catch (const std::bad_alloc &) {
                empty_borrow_threw_bad_alloc = true;
            }
            const bool writes_declared_under_oom = table.declare_writes(4, &span_b, 1);
            const bool empty_writes_declared_under_oom = table.declare_writes(5, nullptr, 0);
            g_fail_host_allocations = false;

            EXPECT_TRUE(borrow_threw_bad_alloc);
            EXPECT_TRUE(empty_borrow_threw_bad_alloc);
            EXPECT_FALSE(writes_declared_under_oom);
            EXPECT_FALSE(empty_writes_declared_under_oom);
            EXPECT_FALSE(table.borrowed(buf_b));
            EXPECT_FALSE(table.written_by_other_run(99, span_b.addr, span_b.bytes));

            // Empty stale replay below the OOM floor must not interfere with later epochs.
            table.retain_retryable(2, /*epoch=*/101);
            table.settle_retryable(2, /*epoch=*/101, /*proven_done=*/true);

            // After OOM ends, successor B acquires borrows and write declarations on slot 2
            // and retains/settles cleanly at a higher epoch.
            ASSERT_TRUE(table.borrow(2, &span_b, 1));
            ASSERT_TRUE(table.declare_writes(2, &span_b, 1));
            EXPECT_TRUE(table.borrowed(buf_b));
            EXPECT_TRUE(table.written_by_other_run(99, span_b.addr, span_b.bytes));

            table.retain_retryable(2, /*epoch=*/151);
            EXPECT_TRUE(table.borrowed(buf_b));
            EXPECT_TRUE(table.written_by_other_run(99, span_b.addr, span_b.bytes));
            table.settle_retryable(2, /*epoch=*/151, /*proven_done=*/true);
            EXPECT_FALSE(table.borrowed(buf_b));
            EXPECT_FALSE(table.written_by_other_run(99, span_b.addr, span_b.bytes));

            // Stale-epoch retain <= OOM floor while a live borrow/write exists fails closed.
            ASSERT_TRUE(table.borrow(2, &span_b, 1));
            ASSERT_TRUE(table.declare_writes(2, &span_b, 1));
            table.retain_retryable(2, /*epoch=*/150);
            table.settle_retryable(2, /*epoch=*/152, /*proven_done=*/true);
            EXPECT_TRUE(table.borrowed(buf_b));
            EXPECT_TRUE(table.written_by_other_run(99, span_b.addr, span_b.bytes));
            exit_with_test_result();
        })(),
        ::testing::ExitedWithCode(0), ""
    );
}

TEST(HbgUrmaNativeRun, OnboardFinalizeEmitsProvedLastUseReceiptWhenZero) {
    constexpr uint64_t kEpoch = 17;
    expect_production_runner_exit(
        [](ProductionA5TestRunner &runner, A5CallStorage &call, OnboardNativeRunContext *carrier) {
            carrier->active_execution->prepared->physical_complete = true;
            runner.poll_complete = true;
            ASSERT_EQ(simpler_poll_run(&runner, call.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
            ASSERT_EQ(simpler_finalize_run(&runner, call.storage), 0);

            uint64_t tag = 1;
            std::memcpy(&tag, call.storage, sizeof(tag));
            EXPECT_EQ(tag, 0u);
            EXPECT_TRUE(consume_proved_last_use(call.storage, get_runtime_size(), kEpoch));
            EXPECT_FALSE(consume_proved_last_use(call.storage, get_runtime_size(), kEpoch));
        },
        kEpoch
    );

    // End-to-end lane verification: a prior observation error followed by a zero-rc finalization
    // still carries the proved-last-use receipt, releasing caller buffers.
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        h.mark_chip_stopped();
        h.domain.set_cqe(h.domain.row, 0, true, 1);
        while (!h.run.progress_observation_nonblocking()) {}
        ASSERT_TRUE(h.lane.poisoned());
        ASSERT_TRUE(h.run.owner_recovery_required());
        ASSERT_EQ(h.carrier->verdict.code, SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED);
        ASSERT_EQ(h.domain.released, 0);

        h.domain.set_cqe(h.domain.row, 0, true);
        expect_throws_runtime_error(
            [&] {
                (void)h.run.wait_until(ChipRun::Deadline::max());
            },
            ""
        );

        EXPECT_TRUE(h.lane.poisoned());
        EXPECT_FALSE(h.run.owner_recovery_required());
        EXPECT_EQ(h.domain.released, 1);
        EXPECT_EQ(h.runner.caller_buffer_retained_count(), 0u);
        EXPECT_NO_THROW(h.worker.free(h.runner.operand));
    });
}

}  // namespace
}  // namespace native_admission_test

class CallerDeviceBufferRetentionTest : public ::testing::Test {
protected:
    static void clear_watermark_entry(CallerDeviceBuffers &table, uint64_t identity) {
        std::scoped_lock lk(table.mu_);
        table.last_retained_epoch_.erase(CallerDeviceBuffers::Identity(identity));
    }
    static uint64_t oom_floor(const CallerDeviceBuffers &table) {
        std::scoped_lock lk(table.mu_);
        return table.watermark_oom_floor_;
    }
};

TEST_F(CallerDeviceBufferRetentionTest, RetainRetryableBelowOomFloorWithLiveBorrowFailsClosed) {
    EXPECT_EXIT(
        ([] {
            CallerDeviceBuffers table;
            void *const buf = reinterpret_cast<void *>(0x50000);
            table.record(buf, 64);
            const CallerDeviceBuffers::Span span{reinterpret_cast<uint64_t>(buf), 64};

            ASSERT_TRUE(table.borrow(2, &span, 1));
            ASSERT_TRUE(table.declare_writes(2, &span, 1));
            clear_watermark_entry(table, 2);

            g_fail_host_allocations = true;
            table.settle_retryable(9, /*epoch=*/200, /*proven_done=*/true);
            g_fail_host_allocations = false;
            EXPECT_EQ(oom_floor(table), 200u);

            table.retain_retryable(2, /*epoch=*/150);
            EXPECT_TRUE(table.borrowed(buf));
            EXPECT_TRUE(table.written_by_other_run(99, span.addr, span.bytes));
            table.release(2, false);
            EXPECT_TRUE(table.borrowed(buf));
            EXPECT_TRUE(table.written_by_other_run(99, span.addr, span.bytes));
            native_admission_test::exit_with_test_result();
        })(),
        ::testing::ExitedWithCode(0), ""
    );
}
