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

#pragma once

#include <memory>

#include "device_runner_base.h"
#include "runtime_c_api.h"

/**
 * #2267's late-read retention fixture: a predecessor that has completed and
 * been read but not finalized, while its successor executes on the same
 * streams.
 *
 * The normal lane protects each run's observation lifetime. In particular,
 * a joinable Program can retain an exclusive stream pair through observation.
 * The probe needs both runs to use the very same pair to distinguish a read
 * of the predecessor's result from a wait for all work on its streams.
 *
 * The probe waits for both predecessor boundaries, retires submission
 * ownership, then lets the successor share the retained pair when it would
 * otherwise acquire its own at launch. It mints the successor's permit while
 * the predecessor still holds its execution claim. Preparation, submission,
 * both drains and finalization use the ordinary runtime operations.
 */
class RunRetentionProbePeer {
public:
    using PreparedExecution = DeviceRunnerBase::PreparedExecution;
    using ActiveExecution = DeviceRunnerBase::ActiveExecution;

    /// Mint the permit here so the launch transaction remains unchanged.
    static LaunchPermit mint_permit(const NativeRunIdentity &identity) { return LaunchPermit(identity); }

    /** This slot's completion fence, which is per slot and keyed on run identity. */
    static RunCompletionFence &fence(DeviceRunnerBase &runner, uint32_t pipeline_slot) {
        return runner.run_fence(pipeline_slot);
    }

    /** The bounded whole-pair synchronize `wait_run_fence` falls back to. */
    static int sync_streams(DeviceRunnerBase &runner, rtStream_t aicpu, rtStream_t aicore) {
        return runner.sync_stream_pair(aicpu, aicore);
    }

    static int stream_sync_timeout_ms(const DeviceRunnerBase &runner) {
        return runner.timeout_config_.stream_sync_timeout_ms;
    }

    /**
     * Release whatever this arch makes a successor's launch wait for, using
     * `prepared`'s already-proven boundary completion.
     *
     * a2a3 retires the run's stream-pair ownership as Complete, which keeps the
     * AICore stream and lets `ensure()` accept the successor. a5 has no pair
     * and nothing to retire, so this is where the two arches genuinely differ
     * rather than where one is a special case of the other.
     *
     * Retires ownership only. The run keeps its pipeline slot, its result
     * region, its fence arming, its runtime and its argument views — which is
     * what leaves its result readable afterwards.
     */
    static int retire_predecessor_ownership(DeviceRunnerBase &runner, PreparedExecution &prepared);

    /**
     * Make `prepared` the run this arch's ordinary drain will accept.
     *
     * A5 keeps progress on the prepared execution. A2/A3 tracks the run's
     * pointer in the stream pair. Both retain the predecessor's drain state
     * across a successor launch, so neither arch needs to restore ownership.
     */
    static void adopt_drain_ownership(DeviceRunnerBase &runner, const PreparedExecution &prepared);
};

/**
 * Run the sequence over a launched predecessor and a prepared successor.
 *
 * `active` is the predecessor, already launched through the ordinary path and
 * still owning device work. `prepared_successor` is prepared on a different
 * pipeline slot and not launched; it is taken by reference because the fixture
 * consumes it only when it actually launches, and a successor it does not
 * launch must go back to the caller still owned.
 *
 * The successor's AIV workload acknowledges entry at `config.successor_gate_addr`
 * and waits for the host release at byte offset 128. Both arms sample its
 * completion while it is held. The direct-read arm keeps it held until after
 * the predecessor read and second sample. The control releases it immediately
 * before the whole-stream synchronize. After drain the probe checks for a
 * device-side gate timeout, which invalidates the observation in either arm.
 *
 * On return a launched successor has drained and `active_successor_out` holds
 * its execution state, so the caller can hand both runs to
 * `simpler_finalize_run` exactly as an ordinary wait would.
 *
 * Every step's status lands in `report`; a device failure part-way through
 * stops the sequence and still returns 0, because the probe's job is to measure
 * rather than to decide. A negative return means the fixture refused its
 * arguments.
 */
int run_retention_probe(
    DeviceRunnerBase &runner, DeviceRunnerBase::ActiveExecution &active,
    std::unique_ptr<DeviceRunnerBase::PreparedExecution> &prepared_successor, const RunRetentionProbeConfig &config,
    RunRetentionProbeReport *report, std::unique_ptr<DeviceRunnerBase::ActiveExecution> *active_successor_out,
    DrainOutcome *successor_drain_out
);
