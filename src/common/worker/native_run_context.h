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
#include "native_run_execution.h"
#include "native_run_phase.h"
#include "native_run_storage_tag.h"
#include "runtime_c_api.h"
#include "runtime.h"

enum class VerdictOrigin : uint8_t {
    None = SIMPLER_RUN_VERDICT_NONE,
    Diagnostics = SIMPLER_RUN_VERDICT_DIAGNOSTICS,
    OffchipEngine = SIMPLER_RUN_VERDICT_OFFCHIP_ENGINE,
    ExecutionStream = SIMPLER_RUN_VERDICT_EXECUTION_STREAM,
};

struct RunVerdict {
    int32_t code{0};
    VerdictOrigin origin{VerdictOrigin::None};
    bool stream_settled{false};

    bool has_error() const noexcept { return code != 0; }
    // A diagnostic can still be superseded by the outstanding stream observation.
    int observable_code(int otherwise = 0) const noexcept {
        return has_error() && (origin != VerdictOrigin::Diagnostics || stream_settled) ? code : otherwise;
    }
    void record_stream_clean() noexcept { stream_settled = true; }
    void record_error(int32_t rc, VerdictOrigin source) noexcept {
        if (rc == 0) return;
        if (source == VerdictOrigin::ExecutionStream) stream_settled = true;
        if (source > origin) {
            origin = source;
            code = rc;
        }
    }
};

/**
 * The single placement-owned carrier for one progressable native lifecycle.
 * It captures immutable selection, identity, acceptance, configuration, and
 * HostApi binding during prepare; later phases never recover them from a
 * runner field or thread-local. The object is address-stable through finalize.
 */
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
        const HostApiOps *host_api_ops, RegionBanks banks_in
    ) :
        runner(runner_in),
        config(config_in),
        descriptor(descriptor_in),
        banks(banks_in),
        host_api(
            runner_in, descriptor_in.pipeline_slot, banks_in, descriptor_in.run_epoch, host_api_ops,
            HostApi::DiagnosticConfig{static_cast<uint32_t>(config_in.enable_chip_swimlane), config_in.enable_pmu > 0}
        ),
        trace_hid(trace_hid_in) {
        // Publish the storage tag only after every potentially-throwing member
        // has been constructed. A failed placement construction must leave the
        // caller-owned slot reusable rather than looking like a prepared run.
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
    RunVerdict verdict;
    int32_t context_refusal_code{0};
    // The backend drain or caller-submission fence returned a final status. It must not run twice.
    bool execution_drain_finished{false};
    bool last_use_proved{false};
    std::optional<std::chrono::steady_clock::time_point> urma_observation_deadline;
    bool urma_timeout_logged{false};
    bool execution_retired{false};
    bool completion_feedback_attempted{false};
    std::atomic<const int32_t *> peer_cancel_request{nullptr};
    int32_t detached_peer_cancel_word{0};
    bool peer_cancel_sent{false};
    std::optional<std::chrono::steady_clock::time_point> peer_cancel_observation_deadline;

    bool bind_peer_cancel(const int32_t *request) {
        const int32_t *current = peer_cancel_request.load(std::memory_order_acquire);
        if (request == nullptr || phase.load(std::memory_order_acquire) != NativeRunPhase::Prepared ||
            (current != nullptr && current != request))
            return false;
        peer_cancel_request.store(request, std::memory_order_release);
        return true;
    }

    void detach_peer_cancel() noexcept {
        const int32_t *current = peer_cancel_request.load(std::memory_order_acquire);
        if (current == nullptr || current == &detached_peer_cancel_word) return;
        const int32_t latched = __atomic_load_n(current, __ATOMIC_ACQUIRE);
        __atomic_store_n(&detached_peer_cancel_word, latched, __ATOMIC_RELEASE);
        peer_cancel_request.store(&detached_peer_cancel_word, std::memory_order_release);
    }

    int poll_peer_cancel() {
        const int32_t *request = peer_cancel_request.load(std::memory_order_acquire);
        if (request == nullptr || peer_cancel_sent || execution_retired || active_execution == nullptr ||
            __atomic_load_n(request, __ATOMIC_ACQUIRE) == 0)
            return 0;
        const int rc = runner->request_peer_cancel(descriptor.pipeline_slot, descriptor.run_epoch);
        if (rc == 0) peer_cancel_sent = true;
        return rc;
    }

    std::optional<int> poll_peer_cancel_progress() {
        const int32_t *request = peer_cancel_request.load(std::memory_order_acquire);
        if (request == nullptr || runner->poll_execution(*active_execution) != SIMPLER_NATIVE_RUN_POLL_NOT_READY)
            return 0;
        const int rc = poll_peer_cancel();
        return rc == 0 ? std::nullopt : std::optional<int>(rc);
    }

    int await_peer_cancel_progress() {
        if (peer_cancel_request.load(std::memory_order_acquire) != nullptr) {
            const int timeout_ms = runner->peer_cancel_wait_timeout_ms();
            const auto start = std::chrono::steady_clock::now();
            // Keep short completions fast, but let a healthy long-running kernel
            // execute without occupying a host core for its entire lifetime.
            const auto spin_until = start + std::chrono::microseconds(100);
            while (true) {
                const auto step = poll_peer_cancel_progress();
                if (step) return *step;
                const auto now = std::chrono::steady_clock::now();
                if (timeout_ms >= 0 && now - start >= std::chrono::milliseconds(timeout_ms))
                    return SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE;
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
        if (rc != 0) return DrainOutcome::device_error(rc);
        const auto drain = runner->drain_execution(*active_execution);
        if (drain.device_rc != SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE || drain.physical_complete)
            execution_drain_finished = true;
        return drain;
    }
    // Captured while the actual arguments exist, before physical retirement
    // releases their Runtime. HOST views never acquire this entitlement.
    bool framework_transfer_eligible{false};
    // This call's finished host-phase export requirement, retained across slot reuse.
    bool clock_alignment_log_required{false};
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
    // A returned finalize may leave a Canonical carrier for cleanup retry.
    // The synchronous output reader is not repeated after it has returned.
    bool caller_prepared{false};
    bool caller_owns_submission{false};
    bool copyback_returned{false};
    bool failure_reported{false};
    int copyback_rc{0};
    bool bindings_released{false};
    bool runner_resources_owned{false};
    bool runner_reserved{false};
    bool runner_claimed{false};

    bool needs_execution_drain() const noexcept {
        // Physical retirement and a clean stream already discharge the normal drain. A failed
        // stream still needs its strong owner to read diagnostics and run device recovery.
        const bool clean_retirement =
            execution_retired && verdict.stream_settled && verdict.origin != VerdictOrigin::ExecutionStream;
        return !execution_drain_finished && !clean_retirement;
    }

    bool chip_stopped() const noexcept {
        return execution_retired || last_use_proved ||
               (active_execution && active_execution->prepared && active_execution->prepared->physical_complete);
    }

    SimplerNativeRunState snapshot(const RunVerdict &observed) const noexcept {
        return {
            static_cast<uint8_t>(chip_stopped()),
            static_cast<uint8_t>(last_use_proved && bindings_released),
            static_cast<uint8_t>(observed.origin),
            static_cast<uint8_t>(observed.stream_settled),
            observed.code,
            context_refusal_code
        };
    }

    NativeRunIdentity identity() const {
        return NativeRunIdentity{
            descriptor.run_epoch, descriptor.generation, descriptor.dispatch_id, descriptor.pipeline_slot
        };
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

/** End object lifetime, then mark the caller-owned storage reusable. */
template <typename Runner>
void destroy_native_run_context(NativeRunContext<Runner> *context) {
    static_assert(sizeof(NativeRunContext<Runner>) >= kNativeRunPrepareReleaseBytes);
    constexpr size_t receipt_bytes = kNativeRunLastUseProvedBytes + sizeof(NativeRunVerdictReceipt);
    static_assert(sizeof(NativeRunContext<Runner>) >= receipt_bytes);
    void *storage = context;
    context->~NativeRunContext<Runner>();
    std::memset(storage, 0, receipt_bytes);
}
