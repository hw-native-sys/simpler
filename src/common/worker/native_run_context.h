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

#include <atomic>
#include <chrono>
#include <optional>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>

#include "call_config.h"
#include "common/host_api.h"
#include "common/platform_config.h"
#include "execution_mode.h"
#include "native_run_execution.h"
#include "native_run_phase.h"
#include "native_run_storage_tag.h"
#include "runtime_c_api.h"
#include "runtime_status/run_error.h"
#include "runtime.h"

class WorkspaceRun;

/**
 * The single placement-owned carrier for one progressable native lifecycle.
 * It captures immutable selection, identity, acceptance, configuration, and
 * HostApi binding during prepare; later phases never recover them from a
 * runner field or thread-local. The object is address-stable through finalize.
 */
static_assert(static_cast<int32_t>(CalendarPgoMode::Default) == CallConfig::kCalendarPgoDefault);
static_assert(static_cast<int32_t>(CalendarPgoMode::GraphOnly) == CallConfig::kCalendarPgoGraphOnly);
static_assert(static_cast<int32_t>(CalendarPgoMode::Disabled) == CallConfig::kCalendarPgoDisabled);

template <typename Runner>
struct NativeRunContext {
    static constexpr uint64_t kMagic = kNativeRunContextMagic;

    NativeRunContext(
        Runner *runner_in, const CallConfig &config_in, uint64_t trace_hid_in, const NativeRunDescriptor &descriptor_in,
        const HostApiOps *host_api_ops
    ) :
        NativeRunContext(
            runner_in, config_in, trace_hid_in, descriptor_in, host_api_ops,
            RegionBanks{descriptor_in.arena_bank, descriptor_in.arena_bank, descriptor_in.arena_bank}
        ) {}

    NativeRunContext(
        Runner *runner_in, const CallConfig &config_in, uint64_t trace_hid_in, const NativeRunDescriptor &descriptor_in,
        const HostApiOps *host_api_ops, RegionBanks banks_in, HostApi::AcquireSplitStaging split_staging = nullptr,
        CalendarFeedbackMode feedback_mode = CalendarFeedbackMode::Synchronous
    ) :
        runner(runner_in),
        config(config_in),
        descriptor(descriptor_in),
        banks(banks_in),
        host_api(
            runner_in, descriptor_in.pipeline_slot, banks_in, host_api_ops,
            HostApi::DiagnosticConfig{static_cast<uint32_t>(config_in.enable_chip_swimlane), config_in.enable_pmu > 0},
            split_staging, feedback_mode, static_cast<CalendarPgoMode>(config_in.calendar_pgo_mode)
        ),
        trace_hid(trace_hid_in) {
        // Publish the storage tag only after every potentially-throwing member
        // has been constructed. A failed placement construction must leave the
        // caller-owned slot reusable rather than looking like a prepared run.
        host_api.set_program_inputs(descriptor.program_inputs);
        magic = kMagic;
    }

    NativeRunContext(const NativeRunContext &) = delete;
    NativeRunContext &operator=(const NativeRunContext &) = delete;
    NativeRunContext(NativeRunContext &&) = delete;
    NativeRunContext &operator=(NativeRunContext &&) = delete;

    /** Publish acceptance only from this run's completed launch receipt. */
    bool publish_acceptance(const LaunchReceipt &receipt) const noexcept {
        if (!receipt.matches(identity())) return false;
        if (descriptor.accepted_state != nullptr) {
            __atomic_store_n(descriptor.accepted_state, descriptor.accepted_value, __ATOMIC_RELEASE);
        }
        return true;
    }

    // A mailbox dispatch has a parent owner. Keep its stream-observation contract.
    bool use_program_error_policy() const {
        if (!PLATFORM_PROGRAM_DEVICE_ERROR || caller_prepared || caller_owns_submission ||
            descriptor.framework_operator || peer_cancel_sent ||
            runner->execution_mode_latch().latched_mode() != SIMPLER_MODE_PROGRAM)
            return false;
        for (const auto byte : descriptor.provenance.owner_instance_id)
            if (byte != 0) return false;
        return true;
    }

    using ExecutionFailure = simpler::runtime_status::ExecutionFailure;

    void record_launch_status(int rc) noexcept {
        completion_rc = rc;
        execution_failure = rc != 0 ? ExecutionFailure::Launch : ExecutionFailure::None;
    }

    // A drain may contribute a failure, a proof of physical completion, or both.
    // Preserve each independently across observation and finalization.
    void record_drain_status(const DrainOutcome &drain) noexcept {
        if (completion_rc != 0) return;
        completion_rc = drain.combined();
        if (drain.device_rc != 0) execution_failure = ExecutionFailure::DeviceDrain;
    }

    void record_drain_outcome(const DrainOutcome &drain) noexcept {
        record_drain_status(drain);
        physical_complete = physical_complete || drain.physical_complete;
    }

    // A submitted or partially submitted run keeps its carrier until the runner
    // proves physical completion. Binding and wait-reference checks still follow.
    int check_finalize_drain(bool launched) const noexcept {
        if (!launched || physical_complete) return 0;
        return completion_rc != 0 ? completion_rc : PTO_RUNTIME_ERR_INTERNAL;
    }

    uint64_t magic{0};
    Runner *runner{nullptr};
    CallConfig config{};
    NativeRunDescriptor descriptor{};
    // The bank selection this context's HostApi was built with; retained
    // resources use the same one rather than re-deriving it from the contract.
    RegionBanks banks{};
    HostApi host_api;
    std::unique_ptr<Runtime> runtime{std::make_unique<Runtime>()};
    uint64_t trace_hid{0};
    uint64_t trace_inv{0};
    long long trace_start_ns{0};
    long long runner_trace_start_ns{0};
    uint64_t clock_log_offset{0};
    int completion_rc{-1};
    int core_swimlane_capture_rc{0};
    // An earlier launch failure owns completion_rc even if the subsequent drain fails.
    // A diagnostics-only drain does not establish an execution failure either.
    ExecutionFailure execution_failure{ExecutionFailure::None};
    bool result_observed{false};
    bool physical_complete{false};
    bool execution_retired{false};
    bool completion_feedback_attempted{false};
    const int32_t *peer_cancel_request{nullptr};
    bool peer_cancel_sent{false};
    std::optional<std::chrono::steady_clock::time_point> peer_cancel_observation_deadline;

    bool bind_peer_cancel(const int32_t *request) {
        if (request == nullptr || phase.load(std::memory_order_acquire) != NativeRunPhase::Prepared ||
            (peer_cancel_request != nullptr && peer_cancel_request != request))
            return false;
        peer_cancel_request = request;
        return true;
    }

    int poll_peer_cancel() {
        if (peer_cancel_request == nullptr || peer_cancel_sent || physical_complete || execution_retired ||
            active_execution == nullptr || __atomic_load_n(peer_cancel_request, __ATOMIC_ACQUIRE) == 0)
            return 0;
        const int rc = runner->request_peer_cancel(*active_execution);
        if (rc == 0) peer_cancel_sent = true;
        return rc;
    }

    std::optional<int> poll_peer_cancel_progress() {
        if (peer_cancel_request == nullptr ||
            runner->poll_execution(*active_execution) != SIMPLER_NATIVE_RUN_POLL_NOT_READY)
            return 0;
        const int rc = poll_peer_cancel();
        return rc == 0 ? std::nullopt : std::optional<int>(rc);
    }

    int await_peer_cancel_progress() {
        if (peer_cancel_request != nullptr) {
            const auto start = std::chrono::steady_clock::now();
            const int timeout_ms = runner->peer_cancel_wait_timeout_ms();
            const auto deadline = peer_cancel_observation_deadline.value_or(
                timeout_ms < 0 ? std::chrono::steady_clock::time_point::max() :
                                 start + std::chrono::milliseconds(timeout_ms)
            );
            // Keep short completions fast, but let a healthy long-running kernel
            // execute without occupying a host core for its entire lifetime.
            const auto spin_until = start + std::chrono::microseconds(100);
            while (true) {
                const auto step = poll_peer_cancel_progress();
                if (step) return *step;
                const auto now = std::chrono::steady_clock::now();
                if (now >= deadline) return SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE;
                if (now >= spin_until) std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        }
        return 0;
    }

    std::optional<int> progress_peer_cancel_observation() {
        const auto step = poll_peer_cancel_progress();
        if (step) return step;
        const int timeout_ms = runner->peer_cancel_wait_timeout_ms();
        if (timeout_ms >= 0) {
            const auto now = std::chrono::steady_clock::now();
            if (!peer_cancel_observation_deadline) {
                peer_cancel_observation_deadline = now + std::chrono::milliseconds(timeout_ms);
            }
            if (now >= *peer_cancel_observation_deadline) return SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE;
        }
        return std::nullopt;
    }

    DrainOutcome drain_with_peer_cancel() {
        const int rc = await_peer_cancel_progress();
        return rc == 0 ? runner->drain_execution(*active_execution) : DrainOutcome::device_error(rc);
    }
    // This call's finished host-phase export requirement, retained across slot reuse.
    bool clock_alignment_log_required{false};
    // Managed staging can outlive both preparation and execution slot ownership.
    std::shared_ptr<WorkspaceRun> workspace;
    // Detached unmanaged HOST staging, owned until output delivery/release.
    void *retired_host_staging{nullptr};
    std::atomic<NativeRunPhase> phase{NativeRunPhase::Prepared};
    std::unique_ptr<typename Runner::PreparedExecution> prepared_execution{};
    std::unique_ptr<typename Runner::ActiveExecution> active_execution{};
    LaunchPermit launch_permit{};
    char trace_attrs[192]{};
    // True only for a launch entry that has not attempted execution-visible
    // submission, or whose returned transaction explicitly reports NotStarted.
    // Backend exceptions return Partial with an active owner, never this proof.
    bool launch_not_started_proven{false};
    bool caller_prepared{false};
    bool caller_owns_submission{false};
    // Terminal NotStarted has a launch verdict even when cleanup needs another attempt.
    bool caller_launch_failed{false};
    bool failure_reported{false};
    bool bindings_released{false};
    bool runner_resources_owned{false};
    bool runner_reserved{false};
    bool runner_claimed{false};

    NativeRunIdentity identity() const {
        return NativeRunIdentity{descriptor.generation, descriptor.dispatch_id, descriptor.pipeline_slot};
    }

    /**
     * This run's whole published identity, by value.
     *
     * Separate from `identity()` because that one carries what later phase
     * calls address the run by, and has no field for `run_id` — which a reader
     * joining an artifact to the submission that produced it needs. The
     * acceptance sink and its value are deliberately absent: they are the
     * caller's pointer and sentinel, and belong to `publish_acceptance` alone.
     */
    NativeRunArtifactIdentity artifact_identity() const {
        NativeRunArtifactIdentity snapshot{};
        snapshot.run_id = descriptor.run_id;
        snapshot.dispatch_id = descriptor.dispatch_id;
        snapshot.generation = descriptor.generation;
        std::memcpy(
            snapshot.owner_instance_id, descriptor.provenance.owner_instance_id, sizeof(snapshot.owner_instance_id)
        );
        snapshot.pipeline_slot = descriptor.pipeline_slot;
        snapshot.chip_rank = descriptor.provenance.chip_rank;
        snapshot.capture_index = descriptor.provenance.capture_index;
        snapshot.task_slot = descriptor.provenance.task_slot;
        snapshot.group_index = descriptor.provenance.group_index;
        snapshot.group_size = descriptor.provenance.group_size;
        return snapshot;
    }
};

/** Only finalize can attest that this context has ended its borrow. */
template <typename Runner>
void destroy_native_run_context(NativeRunContext<Runner> *context, const void *finalized_by = nullptr) {
    static_assert(sizeof(NativeRunContext<Runner>) >= sizeof(NativeRunRelease));
    void *storage = context;
    const NativeRunRelease receipt{0, finalized_by, storage};
    context->~NativeRunContext<Runner>();
    std::memcpy(storage, &receipt, sizeof(receipt));
}

template <typename Context>
SimplerRunCleanup query_native_run_cleanup(DeviceContextHandle ctx, RuntimeHandle storage) noexcept {
    if (!ctx || !storage || reinterpret_cast<uintptr_t>(storage) % alignof(Context) != 0)
        return SIMPLER_RUN_CLEANUP_UNKNOWN;
    uint64_t magic = 0;
    std::memcpy(&magic, storage, sizeof(magic));
    if (magic == kNativeRunContextMagic) {
        const auto *live = static_cast<const Context *>(storage);
        return live->runner == ctx ? SIMPLER_RUN_CLEANUP_RETRYABLE : SIMPLER_RUN_CLEANUP_UNKNOWN;
    }
    // Retained carriers require device recovery. Never dereference a destroyed carrier.
    if (magic != 0 && magic != kNativeRunPrepareReleasedMagic) return SIMPLER_RUN_CLEANUP_UNKNOWN;
    NativeRunRelease receipt{};
    std::memcpy(&receipt, storage, sizeof(receipt));
    return receipt.context == ctx && receipt.storage == storage ? SIMPLER_RUN_CLEANUP_RELEASED :
                                                                  SIMPLER_RUN_CLEANUP_UNKNOWN;
}

// Both platforms keep the prepared context alive while an incomplete wait needs a retry.
inline int run_native_synchronously(
    DeviceContextHandle ctx, RuntimeHandle runtime, int32_t callable_id, const void *args, const CallConfig *config,
    const NativeRunDescriptor *descriptor
) {
    int rc = simpler_prepare_run(ctx, runtime, callable_id, args, config, descriptor);
    if (rc != 0) return rc;
    rc = simpler_launch_run(ctx, runtime);
    if (rc == 0) rc = simpler_wait_run(ctx, runtime);
    if (rc == SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE) return rc;
    const auto result = simpler_finalize_run_with_origin(ctx, runtime, nullptr, 0);
    return simpler::runtime_status::blocking_run_status(result, rc);
}
