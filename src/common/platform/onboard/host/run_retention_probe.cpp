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
 * @file run_retention_probe.cpp
 * @brief #2267's late-read retention measurement.
 */

#include "run_retention_probe.h"

#include <chrono>
#include <cstring>

#include "common/unified_log.h"
#include "host/raii_scope_guard.h"
#include "host/run_outcome_decision.h"
#include "host_log.h"

namespace {

using Clock = std::chrono::steady_clock;

uint64_t elapsed_ns(Clock::time_point since) {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - since).count());
}

void set_reason(RunRetentionProbeReport &report, const char *reason) {
    if (reason == nullptr) {
        report.execution_reason[0] = '\0';
        return;
    }
    std::strncpy(report.execution_reason, reason, sizeof(report.execution_reason) - 1);
    report.execution_reason[sizeof(report.execution_reason) - 1] = '\0';
}

// The successor AIV kernel owns the status word. The host releases it on
// a separate cache line so device status writeback cannot overwrite the release.
constexpr size_t kReleaseOffset = 128;
constexpr int64_t kEntered = 1;

int read_gate_status(uint64_t gate_addr, int64_t &status) {
    const int rc = rtMemcpy(
        &status, sizeof(status), reinterpret_cast<const void *>(gate_addr), sizeof(status), RT_MEMCPY_DEVICE_TO_HOST
    );
    if (rc != 0) {
        LOG_ERROR("run_retention_probe: reading the successor gate failed: %d", rc);
        return rc;
    }
    if (status != 0 && status != kEntered) {
        LOG_ERROR(
            "run_retention_probe: unexpected successor gate status %lld (-1 means timeout)",
            static_cast<long long>(status)
        );
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    return 0;
}

}  // namespace

int run_retention_probe(
    DeviceRunnerBase &runner, DeviceRunnerBase::ActiveExecution &active,
    std::unique_ptr<DeviceRunnerBase::PreparedExecution> &prepared_successor, const RunRetentionProbeConfig &config,
    RunRetentionProbeReport *report, std::unique_ptr<DeviceRunnerBase::ActiveExecution> *active_successor_out,
    DrainOutcome *successor_drain_out
) {
    if (report == nullptr || active_successor_out == nullptr || active.prepared == nullptr) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    const bool want_successor = config.launch_successor != 0;
    if (want_successor && (prepared_successor == nullptr || config.successor_gate_addr == 0)) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    *report = RunRetentionProbeReport{};
    DeviceRunnerBase::PreparedExecution &prepared = *active.prepared;
    const uint32_t slot = prepared.pipeline_slot;
    const auto &result = prepared.kernel_args.run_result;
    if (want_successor && prepared_successor->pipeline_slot == slot) {
        LOG_ERROR("run_retention_probe: both runs name pipeline slot %u; the fixture needs two", slot);
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    // Wait only for the predecessor's two boundaries.
    const int boundary_timeout_ms = config.boundary_timeout_ms != 0 ?
                                        static_cast<int>(config.boundary_timeout_ms) :
                                        RunRetentionProbePeer::stream_sync_timeout_ms(runner);
    const Clock::time_point boundary_start = Clock::now();
    report->boundary_wait_rc = RunRetentionProbePeer::fence(runner, slot).wait(prepared.identity, boundary_timeout_ms);
    report->boundary_wait_ns = elapsed_ns(boundary_start);
    if (report->boundary_wait_rc != 0) {
        LOG_ERROR("run_retention_probe: the predecessor's boundaries did not complete: %d", report->boundary_wait_rc);
        return 0;
    }

    // Step 2 — release only what the successor's launch waits for, on that
    // boundary evidence. The run keeps everything else it owns.
    report->pair_retire_rc = RunRetentionProbePeer::retire_predecessor_ownership(runner, prepared);
    if (report->pair_retire_rc != 0) {
        LOG_ERROR("run_retention_probe: retiring the predecessor's ownership failed: %d", report->pair_retire_rc);
        return 0;
    }

    bool gate_released = false;
    auto release_gate = [&]() {
        const int64_t release = 1;
        const int rc = rtMemcpy(
            reinterpret_cast<void *>(config.successor_gate_addr + kReleaseOffset), sizeof(release), &release,
            sizeof(release), RT_MEMCPY_HOST_TO_DEVICE
        );
        if (rc != 0) {
            LOG_ERROR("run_retention_probe: releasing the successor gate failed: %d", rc);
            if (report->successor_gate_rc == 0) report->successor_gate_rc = rc;
        }
        gate_released = rc == 0;
        return gate_released;
    };

    auto teardown = RAIIScopeGuard([&]() {
        if (*active_successor_out != nullptr) {
            // An early exit (including a partial launch) may leave the AIV waiting.
            if (!gate_released) release_gate();
            const Clock::time_point drain_start = Clock::now();
            // The report carries one code for the successor, and it becomes
            // that run's `completion_rc`, so it takes the composed result:
            // a device error first, with a diagnostics ownership failure still
            // failing the run behind it.
            const DrainOutcome drain = runner.drain_execution(**active_successor_out);
            report->successor_drain_rc = drain.combined();
            report->successor_drain_ns = elapsed_ns(drain_start);
            // The halves kept apart, because the caller has to record a device
            // lifecycle fact from this drain and a diagnostics ownership
            // failure is not evidence about the device.
            if (successor_drain_out != nullptr) *successor_drain_out = drain;
            if (drain.physical_complete && report->successor_started && report->successor_gate_rc == 0) {
                // Timeout is sticky, including the race between the last fence
                // sample and the H2D release. Accept only an acknowledged run.
                int64_t status = 0;
                report->successor_gate_rc = read_gate_status(config.successor_gate_addr, status);
                if (report->successor_gate_rc == 0 && status != kEntered) {
                    LOG_ERROR("run_retention_probe: successor gate lost its entry acknowledgement");
                    report->successor_gate_rc = PTO_RUNTIME_ERR_INTERNAL;
                }
            }
        }
        RunRetentionProbePeer::adopt_drain_ownership(runner, prepared);
    });

    DeviceRunnerBase::PreparedExecution *successor = prepared_successor.get();
    if (want_successor) {
        // Step 3 — exercise a late read on the very same streams. A joinable
        // Program normally acquires an exclusive pair while the predecessor
        // still holds its observation lease. After both boundaries and owner
        // retirement above, the probe can share that lease through both drains.
        if (prepared.stream_owner != nullptr &&
            (!successor->streams.ready() || runner.observes_shared_program_streams(*successor))) {
            successor->stream_owner = prepared.stream_owner;
            successor->stream_lifetime = prepared.stream_lifetime;
            successor->streams = prepared.streams;
        }
        const Clock::time_point launch_start = Clock::now();
        DeviceRunnerBase::LaunchOutcome launch = runner.launch_execution(
            std::move(prepared_successor), RunRetentionProbePeer::mint_permit(successor->identity)
        );
        report->successor_launch_rc = launch.rc;
        *active_successor_out = std::move(launch.active);
        // A launch that never reached the device hands the prepared run back
        // instead of an execution. Returning it to the caller is what keeps its
        // device resources owned by something that will release them.
        prepared_successor = std::move(launch.prepared);
        if (launch.rc != 0 || *active_successor_out == nullptr) {
            LOG_ERROR("run_retention_probe: the successor did not launch: %d", launch.rc);
            return 0;
        }

        if (successor->streams.aicpu != prepared.streams.aicpu ||
            successor->streams.aicore != prepared.streams.aicore) {
            LOG_ERROR("run_retention_probe: the runs must share both streams");
            report->successor_start_rc = PTO_RUNTIME_ERR_INTERNAL;
            return 0;
        }

        // The workload itself acknowledges entry and stays blocked until release.
        const uint64_t start_budget_ns =
            static_cast<uint64_t>(config.successor_start_timeout_ms != 0 ? config.successor_start_timeout_ms : 5000) *
            1000000ULL;
        const Clock::time_point wait_start = Clock::now();
        do {
            int64_t status = 0;
            report->successor_gate_rc = read_gate_status(config.successor_gate_addr, status);
            if (report->successor_gate_rc != 0) break;
            if (status == kEntered) {
                report->successor_started = 1;
                break;
            }
        } while (elapsed_ns(wait_start) < start_budget_ns);
        report->successor_start_ns = elapsed_ns(launch_start);
        if (report->successor_gate_rc != 0) return 0;
        if (report->successor_started == 0) {
            report->successor_start_rc = PTO_RUNTIME_ERR_INTERNAL;
            LOG_ERROR("run_retention_probe: timed out waiting for the successor AIV to enter its gate");
            return 0;
        }
        report->successor_completion_before_read = static_cast<uint32_t>(
            RunRetentionProbePeer::fence(runner, successor->pipeline_slot).poll(successor->identity)
        );
    }

    // The control starts from the same held successor. Release it just before
    // synchronizing, so the stream observer can finish.
    if (config.use_retained_sync != 0) {
        if (want_successor && !release_gate()) return 0;
        const Clock::time_point sync_start = Clock::now();
        report->retained_sync_rc =
            RunRetentionProbePeer::sync_streams(runner, prepared.streams.aicpu, prepared.streams.aicore);
        report->reference_sync_ns = elapsed_ns(sync_start);
        if (report->retained_sync_rc != 0) {
            // A synchronize that failed proves nothing about waiting, so the
            // arm stops here rather than reporting a boundary reading this run
            // did not earn. Teardown still runs.
            LOG_ERROR("run_retention_probe: the control synchronize failed: %d", report->retained_sync_rc);
            return 0;
        }
    }

    // A cached result would bypass the device copy this test exercises.
    if (runner.device_run_result_read_status(result) != RunRecordRead::NotAttempted) {
        LOG_ERROR("run_retention_probe: predecessor record was already read");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    const Clock::time_point read_start = Clock::now();
    runner.read_device_run_result(result);
    report->record_read_ns = elapsed_ns(read_start);

    if (want_successor) {
        report->successor_completion_after_read = static_cast<uint32_t>(
            RunRetentionProbePeer::fence(runner, successor->pipeline_slot).poll(successor->identity)
        );
        if (!gate_released && !release_gate()) return 0;
    }

    const Clock::time_point decide_start = Clock::now();
    RunOutcomeEvidence evidence;
    evidence.boundaries = RunCompletionFence::Completion::Complete;
    evidence.record_read = runner.device_run_result_read_status(result);
    evidence.terminal = runner.device_run_terminal(result);
    const RunExecutionOutcome outcome = decide_run_execution(evidence);
    report->decision_ns = elapsed_ns(decide_start);
    report->execution_state = static_cast<int32_t>(outcome.state);
    report->execution_code = outcome.code;
    report->execution_source = static_cast<uint32_t>(outcome.source);
    set_reason(*report, outcome.reason);

    report->candidate_drain_ns = report->boundary_wait_ns + report->record_read_ns + report->decision_ns;
    return 0;
}
