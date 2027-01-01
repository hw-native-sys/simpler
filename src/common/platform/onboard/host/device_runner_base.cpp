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
 * `DeviceRunnerBase` — onboard host lifecycle shared by a2a3 and a5.
 *
 * Constructor wires the three arenas to call back into `mem_alloc_` via
 * the static trampolines declared in the header. Per-region commit is
 * still driven by the subclass's `setup_static_arena`.
 *
 * Shared lifecycle methods own runner-level resources; architecture-specific
 * launch, completion, and reset behavior remains in each DeviceRunner.
 */

#include "common/native_invocation_evidence.h"
#include "common/module_thread_value.h"
#include "device_runner_base.h"

#include "run_resource_arena.h"
#include "utils/retained_temp_bump.h"

#include <runtime/rt.h>
#include <acl/acl.h>
#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <new>
#include <optional>
#include <type_traits>
#include <sstream>
#include <string_view>

#include "callable.h"
#include "callable_protocol.h"
#include "call_config.h"
#include "chip_callable_layout.h"
#include "common/core_type.h"
#include "common/aicore_runtime_packet.h"
#include "common/host_span_attributes.h"
#include "common/host_api.h"
#include "common/platform_config.h"
#include "common/sdma_warmup_layout.h"
#include "common/unified_log.h"
#include "host/acl_error_log.h"
#include "host/arena_replacement_transaction.h"
#include "host/callable_diagnostics.h"
#include "kernel_platform_ops.h"
#include "host/host_phase_records_artifact.h"
#include "host/joined_diagnostic_eligibility.h"
#include "host/raii_scope_guard.h"
#include "host/run_boundary.h"
#include "host/run_resource_growth.h"
#include "host/runtime_image_storage.h"
#include "host_log.h"
#include "platform_comm/comm.h"
#include "runtime_c_api.h"
#include "task_args_wire.h"
#include "utils/program_tensor_args.h"
#include "utils/temp_buffer_plan.h"
#include "utils/elf_build_id.h"
// `runtime.h` (pulled in via `device_runner_helpers.h` in the base header)
// supplies the per-arch `Handshake` + `Runtime` types used by
// `print_handshake_results` / `bind_callable_to_runtime` /
// `validate_active_callable`.

// Implemented by each runtime's host part (runtime_maker.cpp). Reports the
// AICPU entry symbols this runtime exports beyond the base {exec, init} set, so
// the common AICPU loader carries no runtime-specific symbol knowledge. TMARB
// returns simpler_aicpu_register_callable; host_build_graph returns none.
extern "C" const char *const *runtime_extra_aicpu_symbols(size_t *count);

// The host-orchestrating runtime's graph hand-off, and a weak fallback for a
// runtime that captures on the device: its `dep_gen_host_graph_active()` is
// false, so the runner never asks it for a graph.
extern "C" bool dep_gen_host_graph_active();
extern "C" int dep_gen_host_graph_take(simpler::dfx::host_graph::HostGraphExport *out);

namespace {

// Two independent brackets per idle endpoint. Keep timing events separate
// from completion fences and never synchronize a stream for diagnostics.
void trace_clock_samples(rtStream_t stream, int device_id, int phase) noexcept {
    constexpr std::string_view platform = SIMPLER_PLATFORM_NAME;
    if constexpr (!SIMPLER_HOST_STRACE || (platform != "a5" && platform != "a5sim")) return;
    try {
        if (!device_phase_capture_enabled()) return;
        constexpr long long timeout_ns = 10'000'000;
        for (int sample = 0; sample < 2; ++sample) {
            aclrtEvent event{};
            if (aclrtCreateEvent(&event) != ACL_SUCCESS) return;
            auto release = RAIIScopeGuard([&]() {
                (void)aclrtDestroyEvent(event);
            });
            aclrtEventRecordedStatus status = ACL_EVENT_RECORDED_STATUS_NOT_READY;
            const auto before = STRACE_NOW_NS();
            if (aclrtRecordEvent(event, stream) != ACL_SUCCESS) return;
            long long after;
            do {
                if (aclrtQueryEventStatus(event, &status) != ACL_SUCCESS) return;
                after = STRACE_NOW_NS();
                if (after - before >= timeout_ns) return;
            } while (status != ACL_EVENT_RECORDED_STATUS_COMPLETE);

            uint64_t device_us = 0;
            if (aclrtEventGetTimestamp(event, &device_us) != ACL_SUCCESS || device_us == 0) continue;
            char attrs[SIMPLER_HOST_SPAN_ATTRIBUTES_CAPACITY];
            const int size = std::snprintf(
                attrs, sizeof(attrs), "dev_id=%d phase=%d sample=%d before_ns=%lld after_ns=%lld device_us=%llu",
                device_id, phase, sample, before, after, static_cast<unsigned long long>(device_us)
            );
            if (size < 0 || static_cast<size_t>(size) >= sizeof(attrs)) continue;
            STRACE_HOST_SPAN_AT_A("chip.clock_sample", before, 0, 0, attrs);
        }
    } catch (...) {}
}

void trace_execution_gate(const char *name, const NativeRunIdentity &identity, uint64_t begin, int rc) noexcept {
    try {
        if (!SIMPLER_HOST_STRACE || !unified_log_host_span_enabled()) return;
        char attrs[SIMPLER_HOST_SPAN_ATTRIBUTES_CAPACITY];
        const int size = std::snprintf(
            attrs, sizeof(attrs), "gen=%llu disp=%llu slot=%u rc=%d",
            static_cast<unsigned long long>(identity.generation), static_cast<unsigned long long>(identity.dispatch_id),
            identity.pipeline_slot, rc
        );
        if (size < 0 || static_cast<size_t>(size) >= sizeof(attrs)) return;
        STRACE_HOST_SPAN_AT_A(name, begin, STRACE_NOW_NS() - begin, 1, attrs);
    } catch (...) {}
}

void trace_event_return(const char *name, void *event, int rc, bool status_valid, int status, int timeout_ms) {
    try {
        if (!SIMPLER_HOST_STRACE || !unified_log_host_span_enabled()) return;
        char attrs[SIMPLER_HOST_SPAN_ATTRIBUTES_CAPACITY];
        if (!simpler::host_trace::format_attributes(
                attrs, "e=", event, " rc=", rc, " status_valid=", status_valid, " status=", status,
                " timeout_ms=", timeout_ms, " fresh=1"
            )) {
            STRACE_HOST_SPAN_AT_A("chip.run.proof.invalid", STRACE_NOW_NS(), 0, 1, "truncated=1");
            return;
        }
        STRACE_HOST_SPAN_AT_A(name, STRACE_NOW_NS(), 0, 1, attrs);
    } catch (...) {}
}

void trace_stream_return(const char *role, void *stream, int rc, int timeout_ms) {
    try {
        if (!SIMPLER_HOST_STRACE || !unified_log_host_span_enabled()) return;
        char attrs[SIMPLER_HOST_SPAN_ATTRIBUTES_CAPACITY];
        if (!simpler::host_trace::format_attributes(
                attrs, "role=", role, " s=", stream, " rc=", rc, " timeout_ms=", timeout_ms, " fresh=1"
            )) {
            STRACE_HOST_SPAN_AT_A("chip.run.proof.invalid", STRACE_NOW_NS(), 0, 1, "truncated=1");
            return;
        }
        STRACE_HOST_SPAN_AT_A("chip.run.proof.stream_wait", STRACE_NOW_NS(), 0, 1, attrs);
    } catch (...) {}
}

void trace_observation_start(const NativeRunIdentity &identity, void *aicpu, void *aicore) {
    try {
        if (!SIMPLER_HOST_STRACE || !unified_log_host_span_enabled()) return;
        char attrs[SIMPLER_HOST_SPAN_ATTRIBUTES_CAPACITY];
        if (!simpler::host_trace::format_attributes(
                attrs, "gen=", identity.generation, " disp=", identity.dispatch_id, " slot=", identity.pipeline_slot,
                " aicpu=", aicpu, " aicore=", aicore
            )) {
            STRACE_HOST_SPAN_AT_A("chip.run.proof.invalid", STRACE_NOW_NS(), 0, 1, "truncated=1");
            return;
        }
        STRACE_HOST_SPAN_AT_A("chip.run.proof.observe_begin", STRACE_NOW_NS(), 0, 1, attrs);
    } catch (...) {}
}

void trace_observation_return(
    const NativeRunIdentity &identity, int rc, bool cached, bool physical, bool polled, int poll_result,
    RunCompletionFence::Completion retained
) {
    try {
        if (!SIMPLER_HOST_STRACE || !unified_log_host_span_enabled()) return;
        char attrs[SIMPLER_HOST_SPAN_ATTRIBUTES_CAPACITY];
        if (!simpler::host_trace::format_attributes(
                attrs, "gen=", identity.generation, " disp=", identity.dispatch_id, " slot=", identity.pipeline_slot,
                " rc=", rc, " cached=", cached, " physical=", physical, " polled=", polled, " poll=", poll_result,
                " retained=", static_cast<int>(retained)
            )) {
            STRACE_HOST_SPAN_AT_A("chip.run.proof.invalid", STRACE_NOW_NS(), 0, 1, "truncated=1");
            return;
        }
        STRACE_HOST_SPAN_AT_A("chip.run.proof.observe_return", STRACE_NOW_NS(), 0, 1, attrs);
    } catch (...) {}
}

HostRuntimeTimeoutConfig resolve_onboard_timeout_config() {
    RuntimeTimeoutConfig order_defaults{
        PLATFORM_OP_EXECUTE_TIMEOUT_US, PLATFORM_STREAM_SYNC_TIMEOUT_MS, PLATFORM_SCHEDULER_TIMEOUT_MS
    };
    RuntimeTimeoutParseStatus parse_status;
    RuntimeTimeoutConfig cfg = resolve_runtime_timeout_config(order_defaults, &parse_status);

    if (parse_status.op_execute_env_set && !parse_status.op_execute_valid) {
        const char *op_env = std::getenv(SIMPLER_OP_EXECUTE_TIMEOUT_US_ENV);
        LOG_WARN(
            "%s=%s invalid, using default %llu", SIMPLER_OP_EXECUTE_TIMEOUT_US_ENV, op_env,
            (unsigned long long)order_defaults.op_execute_timeout_us
        );
    }

    if (parse_status.stream_sync_env_set && !parse_status.stream_sync_valid) {
        const char *sync_env = std::getenv(SIMPLER_STREAM_SYNC_TIMEOUT_MS_ENV);
        LOG_WARN(
            "%s=%s invalid, using default %d", SIMPLER_STREAM_SYNC_TIMEOUT_MS_ENV, sync_env,
            order_defaults.stream_sync_timeout_ms
        );
    }

    if (parse_status.scheduler_env_set && !parse_status.scheduler_valid) {
        const char *sched_env = std::getenv(SIMPLER_SCHEDULER_TIMEOUT_MS_ENV);
        LOG_WARN(
            "%s=%s invalid, using default %d", SIMPLER_SCHEDULER_TIMEOUT_MS_ENV, sched_env,
            order_defaults.scheduler_timeout_ms
        );
    }

    bool host_timeout_env_set =
        parse_status.op_execute_env_set || parse_status.stream_sync_env_set || parse_status.scheduler_env_set;
    RuntimeTimeoutOrderStatus order_status = validate_runtime_timeout_order(cfg);
    // The scheduler override is forwarded to the device (via InitArgs at init)
    // only when explicitly set, valid, and consistent with the op/stream
    // ordering. 0 means "no override" — the AICPU scheduler then keeps its
    // compile-time default. op/stream remain host-side acl knobs.
    int32_t scheduler_override = (parse_status.scheduler_env_set && parse_status.scheduler_valid &&
                                  order_status == RuntimeTimeoutOrderStatus::OK) ?
                                     cfg.scheduler_timeout_ms :
                                     0;
    if (host_timeout_env_set && order_status != RuntimeTimeoutOrderStatus::OK) {
        LOG_WARN(
            "Ignoring timeout env overrides: %s (scheduler=%d ms, op_execute=%llu us, stream_sync=%d ms)",
            runtime_timeout_order_status_name(order_status), cfg.scheduler_timeout_ms,
            (unsigned long long)cfg.op_execute_timeout_us, cfg.stream_sync_timeout_ms
        );
        return HostRuntimeTimeoutConfig{
            order_defaults.op_execute_timeout_us, order_defaults.stream_sync_timeout_ms, scheduler_override
        };
    }
    return HostRuntimeTimeoutConfig{cfg.op_execute_timeout_us, cfg.stream_sync_timeout_ms, scheduler_override};
}

/**
 * The ACL event operations a `RunCompletionFence` is built on.
 *
 * `aclrtCreateEventExWithFlag` rather than the plain form because its events
 * re-record without an `aclrtResetEvent`, which is what lets one slot's pair
 * serve every run it hosts. `ACL_EVENT_SYNC` is the completion-only flag: these
 * boundaries are never read for a timestamp, so they carry none of the timeline
 * cost a readable event would.
 *
 * `aclrtQueryEventStatus` reports not-ready as a status rather than an error
 * code, so a pending boundary is never confused with a failed query.
 */
RunCompletionFence::DeviceEventOps make_acl_event_ops() {
    RunCompletionFence::DeviceEventOps ops;
    ops.create = [](void **out_event) -> int {
        aclrtEvent event = nullptr;
        aclError rc = aclrtCreateEventExWithFlag(&event, ACL_EVENT_SYNC);
        if (rc != ACL_SUCCESS) {
            LOG_ERROR("aclrtCreateEventExWithFlag (run completion boundary) failed: %d", static_cast<int>(rc));
            ACL_LOG_ERROR_DETAIL(rc);
            return static_cast<int>(rc);
        }
        *out_event = event;
        return 0;
    };
    ops.record = [](void *event, void *stream) -> int {
        aclError rc = aclrtRecordEvent(static_cast<aclrtEvent>(event), static_cast<aclrtStream>(stream));
        if (rc != ACL_SUCCESS) {
            LOG_ERROR("aclrtRecordEvent (run completion boundary) failed: %d", static_cast<int>(rc));
            ACL_LOG_ERROR_DETAIL(rc);
            return static_cast<int>(rc);
        }
        return 0;
    };
    ops.query = [](void *event, bool *complete) -> int {
        aclrtEventRecordedStatus status = ACL_EVENT_RECORDED_STATUS_NOT_READY;
        aclError rc = aclrtQueryEventStatus(static_cast<aclrtEvent>(event), &status);
        if (rc != ACL_SUCCESS || status == ACL_EVENT_RECORDED_STATUS_COMPLETE) {
            trace_event_return(
                "chip.run.proof.event_query", event, static_cast<int>(rc), rc == ACL_SUCCESS,
                rc == ACL_SUCCESS ? static_cast<int>(status) : 0, 0
            );
        }
        if (rc != ACL_SUCCESS) {
            LOG_ERROR("aclrtQueryEventStatus (run completion boundary) failed: %d", static_cast<int>(rc));
            ACL_LOG_ERROR_DETAIL(rc);
            return static_cast<int>(rc);
        }
        *complete = status == ACL_EVENT_RECORDED_STATUS_COMPLETE;
        return 0;
    };
    ops.wait = [](void *event, int timeout_ms) -> int {
        STRACE_DETAIL("chip.run.wait_event");
        aclError rc = aclrtSynchronizeEventWithTimeout(static_cast<aclrtEvent>(event), timeout_ms);
        trace_event_return("chip.run.proof.event_wait", event, static_cast<int>(rc), false, 0, timeout_ms);
        return rc == ACL_SUCCESS ? 0 : static_cast<int>(rc);
    };
    ops.destroy = [](void *event) -> int {
        aclError rc = aclrtDestroyEvent(static_cast<aclrtEvent>(event));
        if (rc != ACL_SUCCESS) {
            LOG_ERROR("aclrtDestroyEvent (run completion boundary) failed: %d", static_cast<int>(rc));
            ACL_LOG_ERROR_DETAIL(rc);
            return static_cast<int>(rc);
        }
        return 0;
    };
    return ops;
}

}  // namespace

DeviceRunnerBase::LaunchOutcome
DeviceRunnerBase::launch_execution(std::unique_ptr<PreparedExecution> prepared, LaunchPermit permit) noexcept {
    LaunchOutcome outcome;
    outcome.prepared = std::move(prepared);
    if (outcome.prepared == nullptr) return outcome;

    std::unique_ptr<ActiveExecution> active;
    LaunchTransactionResult transaction;
    try {
        active = std::make_unique<ActiveExecution>(nullptr, LaunchProgress::NotStarted);
        transaction.rc = reserve_program_outputs(*outcome.prepared);
    } catch (...) {
        transaction.rc = PTO_RUNTIME_ERR_INTERNAL;
    }

    try {
        if (transaction.rc == 0) transaction = launch_execution_impl(*outcome.prepared, std::move(permit));
    } catch (...) {
        // Backend exceptions carry no proof that the device saw no submission.
        transaction.rc = PTO_RUNTIME_ERR_INTERNAL;
        transaction.progress = LaunchProgress::Partial;
    }
    if (acl_error_requires_device_reset(transaction.rc)) note_device_unusable(transaction.rc);
    outcome.rc = transaction.rc;
    outcome.progress = transaction.progress;
    outcome.receipt = std::move(transaction.receipt);
    if (transaction.progress == LaunchProgress::NotStarted) {
        outcome.prepared->output_staging.reset();
        outcome.prepared->phase_staging = nullptr;
        outcome.prepared->direct_output_copy = false;
        if (!outcome.prepared->diagnostic_window_open) {
            const bool withdrawn = withdraw_unlaunched_collectors_for_run(
                outcome.prepared->dfx, outcome.prepared->kernel_args.args.dfx_recording_key
            );
            if (outcome.prepared->execution_gate) {
                if (withdrawn) outcome.prepared->gate_swimlane_admitted = false;
                else outcome.rc = PTO_RUNTIME_ERR_INVALID_STATE;
            }
        }
        bool caller_retired = false;
        try {
            caller_retired = submission_storage_[outcome.prepared->pipeline_slot]->caller_order->retire(
                                 outcome.prepared->identity
                             ) == 0;
        } catch (...) {}
        if (!caller_retired) {
            // A failed rollback proof retains active ownership without proving
            // that a kernel was submitted.
            if (outcome.rc == 0) outcome.rc = PTO_RUNTIME_ERR_INTERNAL;
            outcome.progress = LaunchProgress::Partial;
        }
    }
    if (outcome.progress != LaunchProgress::NotStarted) {
        active->prepared = std::move(outcome.prepared);
        active->progress = outcome.progress;
        outcome.active = std::move(active);
    }
    const auto *execution = outcome.active ? outcome.active->prepared.get() : outcome.prepared.get();
    // Publication can succeed before a failed fork or a skipped AICPU
    // launch. Only a complete submission can produce this run's timing.
    if (outcome.rc == 0 && outcome.progress == LaunchProgress::Complete &&
        execution->kernel_args.args.device_wall_data_base != 0) {
        device_timing_armed_[execution->pipeline_slot] = true;
    }
    if (outcome.poisoned() && (execution == nullptr || !execution->caller_owns_submission)) {
        // Ownership and the launch result survive a failure in recovery itself.
        try {
            note_recover_device_or_mark_unusable(outcome.rc);
        } catch (...) {}
    }
    return outcome;
}

int DeviceRunnerBase::prepare_execution_gate(PreparedExecution &prepared) {
    if (!supports_execution_gate() || prepared.caller_stream != nullptr || prepared.caller_owns_submission ||
        prepared.identity.dispatch_id == 0 || prepared.identity.generation == 0 ||
        !execution_gate_diagnostics_eligible(prepared) || timeout_config_.stream_sync_timeout_ms <= 0)
        return PTO_RUNTIME_ERR_UNSUPPORTED;
    if (prepared.execution_gate) return PTO_RUNTIME_ERR_INVALID_STATE;
    int rc = enter_run_thread();
    if (rc != 0) return rc;
    const uint64_t gate_begin = STRACE_NOW_NS();
    auto gate_trace = RAIIScopeGuard([&] {
        trace_execution_gate("chip.run.gate.prepare", prepared.identity, gate_begin, rc);
    });
    auto gate = std::make_shared<NativeExecutionGate>(prepared.identity, timeout_config_.stream_sync_timeout_ms);
    {
        // An unfenced initialization or release remains reachable through confirmed reset.
        std::lock_guard<std::mutex> lock(execution_gates_mu_);
        execution_gates_.insert(gate);
    }
    prepared.execution_gate = gate;
    rc = gate->initialize([this](void **ptr, size_t bytes) {
        return allocate_required_pinned_host(ptr, bytes, aclrtMallocHost);
    });
    if (rc != 0) {
        if (acl_error_requires_device_reset(rc) || !can_accept_run()) {
            note_device_unusable(rc);
            gate->suppress_destructor_retire();
            return rc;
        }
        const int retire_rc = gate->retire(false);
        if (retire_rc == 0) {
            std::lock_guard<std::mutex> lock(execution_gates_mu_);
            execution_gates_.erase(prepared.execution_gate);
            prepared.execution_gate.reset();
        } else {
            note_device_unusable(acl_error_requires_device_reset(retire_rc) ? retire_rc : rc);
            if (acl_error_requires_device_reset(retire_rc)) return retire_rc;
        }
        return rc;
    }
    rc = bind_execution_gate(prepared);
    if (rc != 0) {
        const int rollback_rc = rollback_unsubmitted_execution_gate(prepared);
        if (rollback_rc != 0) return rollback_rc;
    }
    return rc;
}

bool DeviceRunnerBase::execution_gate_diagnostics_eligible(const PreparedExecution &prepared) const {
    const auto &dfx = prepared.dfx;
    if (!dfx.diagnostics_any()) return true;
    return dfx.chip_swimlane_enabled() && !dfx.core_swimlane_enabled() && !dfx.dump_args_enabled() &&
           !dfx.pmu_enabled && !dfx.dep_gen_enabled && !dfx.scope_stats_enabled &&
           chip_swimlane_collector_.retains_runs();
}

int DeviceRunnerBase::rollback_unsubmitted_execution_gate(PreparedExecution &prepared) {
    if (!prepared.execution_gate) return 0;
    if (!prepared.execution_gate->never_submitted() || prepared.gate_swimlane_admitted)
        return PTO_RUNTIME_ERR_INVALID_STATE;
    const int rc = retire_execution_gate(prepared, false);
    if (rc != 0) return rc;
    prepared.execution_gate.reset();
    prepared.kernel_args.args.execution_gate_address = 0;
    prepared.kernel_args.args.execution_gate_identity = 0;
    prepared.kernel_args.args.execution_gate_generation = 0;
    prepared.gate_swimlane_admitted = false;
    return 0;
}

int DeviceRunnerBase::withdraw_gate_cancelled_swimlane(PreparedExecution &prepared) {
    if (!prepared.execution_gate || !prepared.execution_gate->cancelled()) return PTO_RUNTIME_ERR_INVALID_STATE;
    if (!prepared.dfx.diagnostics_any() || prepared.gate_swimlane_withdrawn) return 0;
    if (!execution_gate_diagnostics_eligible(prepared) || !prepared.gate_swimlane_admitted ||
        !prepared.physical_complete || prepared.runtime == nullptr)
        return PTO_RUNTIME_ERR_INVALID_STATE;
    bool aic = false;
    bool aiv = false;
    for (int index = 0; index < prepared.num_aicore; ++index) {
        aic = aic || prepared.runtime->core_type_rule(index) == CoreType::AIC;
        aiv = aiv || prepared.runtime->core_type_rule(index) == CoreType::AIV;
    }
    const uint64_t withdrawal_begin = STRACE_NOW_NS();
    int withdrawal_rc = PTO_RUNTIME_ERR_INVALID_STATE;
    auto withdrawal_trace = RAIIScopeGuard([&] {
        trace_execution_gate(
            "chip.run.gate.never_started.withdraw", prepared.identity, withdrawal_begin, withdrawal_rc
        );
    });
    const auto proof = prepared.execution_gate->prove_producer_never_started(prepared.identity, aic, aiv);
    if (!proof) return PTO_RUNTIME_ERR_INVALID_STATE;
    if (!chip_swimlane_collector_.withdraw_never_started_run(prepared.kernel_args.args.dfx_recording_key, *proof)) {
        note_device_unusable(PTO_RUNTIME_ERR_INVALID_STATE);
        return PTO_RUNTIME_ERR_INVALID_STATE;
    }
    dfx_execution_.cancel(prepared.kernel_args.args.dfx_recording_key);
    prepared.gate_swimlane_withdrawn = true;
    withdrawal_rc = 0;
    return 0;
}

int DeviceRunnerBase::release_execution_gate(PreparedExecution &prepared, ExecutionGateDecision decision) {
    const auto &gate = prepared.execution_gate;
    const auto &identity = prepared.identity;
    if (!gate || gate->identity() != identity) return PTO_RUNTIME_ERR_INVALID_STATE;
    const uint64_t release_begin = STRACE_NOW_NS();
    int rc = enter_run_thread();
    if (rc == 0) rc = gate->release(decision);
    trace_execution_gate(
        decision == ExecutionGateDecision::Go ? "chip.run.gate.go" : "chip.run.gate.cancel", identity, release_begin, rc
    );
    return rc;
}

int DeviceRunnerBase::validate_execution_gate(PreparedExecution &prepared) {
    if (!prepared.execution_gate) return 0;
    bool aic = false;
    bool aiv = false;
    for (int index = 0; index < prepared.num_aicore; ++index) {
        aic = aic || prepared.runtime->core_type_rule(index) == CoreType::AIC;
        aiv = aiv || prepared.runtime->core_type_rule(index) == CoreType::AIV;
    }
    const uint64_t validation_begin = STRACE_NOW_NS();
    const int rc = prepared.execution_gate->validate_completed(aic, aiv);
    trace_execution_gate("chip.run.gate.release_complete", prepared.identity, validation_begin, rc);
    return rc;
}

int DeviceRunnerBase::retire_execution_gate(PreparedExecution &prepared, bool complete) {
    if (!prepared.execution_gate) return 0;
    if (prepared.execution_gate->cancelled() && prepared.gate_swimlane_admitted && !prepared.gate_swimlane_withdrawn)
        return PTO_RUNTIME_ERR_INVALID_STATE;
    if (!can_accept_run()) {
        // Leave the gate registered in execution_gates_ for fatal abandon
        // without synchronizing or freeing on a faulted device, and suppress
        // destructor-driven retire if fatal reset later fails to confirm.
        prepared.execution_gate->suppress_destructor_retire();
        return PTO_RUNTIME_ERR_INVALID_STATE;
    }
    const int rc = prepared.execution_gate->retire(complete);
    if (rc != 0) {
        note_device_unusable(rc);
        return rc;
    }
    std::lock_guard<std::mutex> lock(execution_gates_mu_);
    execution_gates_.erase(prepared.execution_gate);
    return 0;
}

DeviceRunnerBase::DeviceRunnerBase() {
    heap_pool_ =
        std::make_shared<ScratchPool>(&arena_alloc_trampoline, &arena_free_trampoline, this, [this](void *raw) {
            on_heap_released(raw);
        });
    queued_waits_ = std::make_unique<QueuedStreamWaits>(make_acl_event_ops());
    commit_run_resources(kDefaultRunResourceSets, build_run_resources(kDefaultRunResourceSets));
}

DeviceRunnerBase::~DeviceRunnerBase() {
    destroying_ = true;
    if (device_unusable_observed_.load(std::memory_order_acquire)) {
        load_aicpu_op_.ForgetWithoutUnload();
        mem_alloc_.abandon_after_device_failure();
        std::lock_guard<std::mutex> lock(execution_gates_mu_);
        for (const auto &gate : execution_gates_) {
            if (gate) gate->suppress_destructor_retire();
        }
    }
}

/**
 * Build every per-set resource for `granted`, publish none.
 *
 * Phase one of the grant. Every allocation this context's sizing needs happens
 * here, into detached storage, so a failure anywhere leaves this runner exactly
 * as it was — at its previous grant, with every table consistent and every
 * pointer-held entry still constructed. The alternative, resizing members one at
 * a time, leaves the earlier tables at the new count and the later ones at the
 * old with nothing able to tell which, and leaves the pointer-held tables full of
 * nulls that every reader and the whole cleanup path dereference.
 */
DeviceRunnerBase::RunResourceStaging DeviceRunnerBase::build_run_resources(size_t granted) {
    RunResourceStaging staged;
    staged.native_run_reservations = RunResourceSlots<NativeRunReservation>::build(granted);
    staged.active_native_runs = RunResourceSlots<NativeRunClaim>::build(granted);
    staged.temporary_storage =
        RunResourceSlots<std::shared_ptr<PreparedRunResources::TemporaryStorage>>::build(granted);
    for (auto &storage : staged.temporary_storage)
        storage = std::make_shared<PreparedRunResources::TemporaryStorage>();
    staged.graph_staging = RunResourceSlots<RetainedGraphStaging>::build(granted);
    staged.scheduler_state_storage = RunResourceSlots<SchedulerBindStorage>::build(granted);
    staged.host_transfer_staging = RunResourceSlots<HostTransferStagingSlot>::build(granted);
    for (auto &slot : staged.host_transfer_staging)
        slot.checked_out = std::make_unique<std::atomic<bool>>(false);
    staged.orchestration_scratch = RunResourceSlots<std::shared_ptr<void>>::build(granted);
    staged.prepare_plans = RunResourceSlots<std::shared_ptr<void>>::build(granted);
    staged.sm_mirrors = RunResourceSlots<RetainedSmMirror>::build(granted);
    staged.run_image_stagings = RunResourceSlots<std::shared_ptr<PreparedRunResources::ImageStorage>>::build(granted);
    staged.submission_storage = RunResourceSlots<std::shared_ptr<PreparedSubmissionStorage>>::build(granted);
    for (auto &storage : staged.submission_storage)
        storage = make_submission_storage();
    staged.device_run_timing = RunResourceSlots<DeviceRunTiming>::build(granted);
    staged.device_timing_armed = RunResourceSlots<bool>::build(granted);
    staged.host_phase_runs = RunResourceSlots<HostPhaseRunState>::build(granted);
    staged.run_resource_costs = RunResourceSlots<RunResourceCost>::build(granted);

    // Arena banks carry constructor arguments. Built here rather than filled
    // in after a resize, so no table is ever visible holding a null entry.
    staged.arena_banks = RunResourceSlots<std::shared_ptr<ArenaBank>>::build(granted);
    for (std::shared_ptr<ArenaBank> &bank : staged.arena_banks) {
        bank = std::make_shared<ArenaBank>(&arena_alloc_trampoline, &arena_free_trampoline, this);
    }

    // The wait table takes two entries per set.
    staged.queued_waits = QueuedStreamWaits::build(granted);
    staged.arch = build_arch_run_resources(granted);
    return staged;
}

/**
 * Adopt a built grant. Never throws, which is what makes it atomic.
 *
 * Every member below is replaced by a container swap, so the whole set of tables
 * moves from the old count to the new one with no observable state in between.
 */
void DeviceRunnerBase::commit_run_resources(size_t granted, RunResourceStaging &&staged) noexcept {
    native_run_reservations_.commit(std::move(staged.native_run_reservations));
    active_native_runs_.commit(std::move(staged.active_native_runs));
    temporary_storage_.commit(std::move(staged.temporary_storage));
    graph_staging_.commit(std::move(staged.graph_staging));
    scheduler_state_storage_.commit(std::move(staged.scheduler_state_storage));
    host_transfer_staging_.commit(std::move(staged.host_transfer_staging));
    orchestration_scratch_.commit(std::move(staged.orchestration_scratch));
    prepare_plans_.commit(std::move(staged.prepare_plans));
    sm_mirrors_.commit(std::move(staged.sm_mirrors));
    run_image_stagings_.commit(std::move(staged.run_image_stagings));
    arena_banks_.commit(std::move(staged.arena_banks));
    submission_storage_.commit(std::move(staged.submission_storage));
    device_run_timing_.commit(std::move(staged.device_run_timing));
    device_timing_armed_.commit(std::move(staged.device_timing_armed));
    host_phase_runs_.commit(std::move(staged.host_phase_runs));
    run_resource_costs_.commit(std::move(staged.run_resource_costs));
    if (queued_waits_ != nullptr) queued_waits_->commit(std::move(staged.queued_waits));
    commit_arch_run_resources(std::move(staged.arch));
    // Last: until this is published, no run may name a set in the new tables,
    // and every bound check still answers for the previous grant.
    granted_run_resource_sets_ = granted;
}

bool DeviceRunnerBase::set_run_resource_grant(size_t granted) {
    if (prepared_storage_in_use()) return false;
    if (granted == 0) return false;
    if (granted == granted_run_resource_sets_) return true;
    if (std::any_of(prepare_plans_.begin(), prepare_plans_.end(), [](const auto &plan) {
            return plan != nullptr;
        }))
        return false;
    // Kernel initialization creates device handles in these exact slot owners.
    // Replacing the grant afterward would drop those owners without checked close.
    if (execution_mode_latch().is_kernel() && kernel_exec_state_.phase() != KernelContextPhase::New) return false;
    // Anything already committed belongs to a set at its current index, and a
    // run's lease names its set by that index, so the grant is settled before
    // the first run and never while one is in flight. Each owner that can answer
    // for itself is asked here, before anything is built.
    {
        std::lock_guard<std::mutex> lk(native_run_mu_);
        if (active_native_run_count_ != 0) return false;
        for (const NativeRunReservation &reservation : native_run_reservations_) {
            if (reservation.owner != nullptr) return false;
        }
    }
    {
        std::lock_guard<std::mutex> storage_lock(prepared_storage_mutex_);
        if (!retired_pinned_host_storage_.empty()) return false;
        for (const SchedulerBindStorage &bind : scheduler_state_storage_) {
            if ((bind.execution.host && bind.execution.host->is_pinned()) ||
                (bind.profiling.host && bind.profiling.host->is_pinned()) || bind.execution.device ||
                bind.profiling.device) {
                return false;
            }
        }
        for (const auto &staging : host_transfer_staging_) {
            if ((staging.storage && staging.storage->is_pinned()) ||
                (staging.checked_out && staging.checked_out->load(std::memory_order_acquire))) {
                return false;
            }
        }
    }
    for (const std::shared_ptr<ArenaBank> &bank : arena_banks_) {
        if (bank != nullptr && (bank->gm_heap->arena.is_committed() || bank->gm_sm->arena.is_committed() ||
                                bank->runtime_pool->arena.is_committed())) {
            return false;
        }
    }
    if (queued_waits_ != nullptr && !queued_waits_->grant_is_replaceable()) return false;
    if (!workspace_.grant_is_replaceable()) return false;
    if (!arch_run_resources_are_replaceable()) return false;

    // Build first, publish second. A failure here leaves the previous grant
    // whole and usable, which is what makes a refused grant a startup failure
    // rather than a corrupted runner that cleanup then walks.
    try {
        RunResourceStaging staged = build_run_resources(granted);
        if (!auto_admission_.replace_grant(granted)) return false;
        commit_run_resources(granted, std::move(staged));
    } catch (...) {
        LOG_ERROR(
            "set_run_resource_grant: could not build %zu run-resource sets; keeping the previous grant of %zu", granted,
            granted_run_resource_sets_
        );
        return false;
    }
    return true;
}

uint64_t DeviceRunnerBase::arena_bank_gm_heap_base(uint32_t bank_id) const {
    if (bank_id >= arena_banks_.size()) return 0;
    const ArenaBank &bank = *arena_banks_[bank_id];
    return bank.gm_heap->arena.is_committed() ? reinterpret_cast<uint64_t>(bank.gm_heap->arena.base()) : 0;
}

uint64_t DeviceRunnerBase::retained_temp_addr(uint32_t slot_id) const {
    if (slot_id >= temporary_storage_.size()) return 0;
    return reinterpret_cast<uint64_t>(temporary_storage_[slot_id]->base);
}

void *DeviceRunnerBase::allocate_tensor(std::size_t bytes) { return mem_alloc_.alloc(bytes); }

static bool requires_device_reset(int rc);
static constexpr bool kA5CallerMemory =
    std::string_view{SIMPLER_PLATFORM_NAME} == "a5" || std::string_view{SIMPLER_PLATFORM_NAME} == "a5sim";

std::unique_lock<std::mutex> DeviceRunnerBase::lock_caller_memory() {
    if (!kA5CallerMemory) return {};
    return std::unique_lock<std::mutex>(caller_memory_mu_);
}

int DeviceRunnerBase::enter_caller_memory() {
    if (!kA5CallerMemory) return 0;
    if (!can_accept_caller_memory()) return PTO_RUNTIME_ERR_INTERNAL;
    if (device_id_ == -1) return 0;
    // ACL can own the device before the execution timeout is configured.
    return execution_mode_latch().is_kernel() ? validate_current_context() : bind_current_thread(device_id_);
}

void *DeviceRunnerBase::allocate_caller_buffer(std::size_t bytes) {
    auto caller_memory_lock = lock_caller_memory();
    if (terminal_reset_confirmed()) return nullptr;
    int rc = enter_caller_memory();
    void *ptr = rc == 0 ? mem_alloc_.alloc(bytes, &rc, /*caller_owned=*/true) : nullptr;
    if (rc != 0) {
        if (kA5CallerMemory && requires_device_reset(rc)) note_device_unusable(rc);
        return nullptr;
    }
    if (ptr == nullptr) return nullptr;
    try {
        caller_device_buffers_.record(ptr, bytes);
    } catch (...) {
        // Recording allocates, and the entry is what makes this allocation the caller's. Without
        // it the caller would be handed nothing while the device memory stayed committed to no
        // one, so attempt rollback before reporting the failed allocation. A failed
        // rollback retains the allocator record for owner close. No run has seen the address.
        const int rollback_rc = free_tensor(ptr);
        if (kA5CallerMemory && requires_device_reset(rollback_rc)) note_device_unusable(rollback_rc);
        LOG_ERROR("allocate_caller_buffer: could not record %zu bytes (rollback=%d)", bytes, rollback_rc);
        return nullptr;
    }
    return ptr;
}

int DeviceRunnerBase::adopt_caller_buffer(
    void *base, size_t logical_bytes, size_t physical_bytes, MemoryAllocator::StorageReleaseFn release_storage,
    void *storage
) {
    auto caller_memory_lock = lock_caller_memory();
    if (terminal_reset_confirmed()) return PTO_RUNTIME_ERR_INVALID_STATE;
    if (kA5CallerMemory && !can_accept_caller_memory()) return PTO_RUNTIME_ERR_INTERNAL;
    if (caller_device_buffers_.recorded(base)) return PTO_RUNTIME_ERR_INVALID_STATE;
    caller_device_buffers_.record(base, logical_bytes);
    try {
        if (mem_alloc_.adopt(base, logical_bytes, physical_bytes, release_storage, storage)) return 0;
    } catch (...) {
        caller_device_buffers_.forget_if_unborrowed(base);
        throw;
    }
    caller_device_buffers_.forget_if_unborrowed(base);
    return PTO_RUNTIME_ERR_INVALID_STATE;
}

int DeviceRunnerBase::free_caller_buffer(void *dev_ptr) {
    if (dev_ptr == nullptr) return 0;
    auto caller_memory_lock = lock_caller_memory();
    int status = PTO_RUNTIME_ERR_INVALID_STATE;
    if (!caller_device_buffers_.forget_if_unborrowed(dev_ptr, [&] {
            status = enter_caller_memory();
            if (status == 0) status = free_tensor(dev_ptr);
            return status == 0;
        })) {
        if (kA5CallerMemory && requires_device_reset(status)) note_device_unusable(status);
        LOG_ERROR(
            "free_caller_buffer: %p release refused or failed with status %d (%zu borrows, %zu retained references)",
            dev_ptr, status, caller_device_buffers_.borrow_count(), caller_device_buffers_.retained_count()
        );
        return status;
    }
    return 0;
}

bool DeviceRunnerBase::borrow_caller_buffers(
    uint64_t identity, const CallerDeviceBuffers::Span *spans, std::size_t count
) {
    return caller_device_buffers_.borrow(identity, spans, count, device_id_ == -1);
}

void DeviceRunnerBase::release_caller_buffers(uint64_t identity, bool keep) {
    caller_device_buffers_.release(identity, keep);
}

bool DeviceRunnerBase::retire_caller_buffer_carrier(const void *owner, const NativeRunIdentity &identity) {
    std::lock_guard<std::mutex> native_lock(native_run_mu_);
    const auto reserved =
        std::find_if(native_run_reservations_.begin(), native_run_reservations_.end(), [&](const auto &entry) {
            return owner != nullptr && entry.owner == owner && entry.identity == identity;
        });
    if (reserved == native_run_reservations_.end()) return false;
    // Ordinary lane reservations leave slot borrows with their caller.
    if (!reserved->independent_preparation) return true;
    caller_device_buffers_.detach_reference(owner);
    // The reservation still belongs to this exact call; a delayed close cannot erase a successor.
    caller_device_buffers_.release_slot(static_cast<uint64_t>(identity.pipeline_slot) + 1);
    return true;
}

int DeviceRunnerBase::free_tensor(void *dev_ptr) {
    if (dev_ptr != nullptr) {
        // Before the pages go: a mapping outliving them would hand a live host
        // VA to whatever the driver puts there next.
        if (child_memory_host_views_.take(dev_ptr)) {
            unregister_device_memory_from_host(dev_ptr);
        }
        return mem_alloc_.free(dev_ptr);
    }
    return 0;
}

void *DeviceRunnerBase::acquire_child_memory_host_view(void *dev_ptr, std::size_t bytes) {
    if (dev_ptr == nullptr || bytes == 0) return nullptr;

    void *alloc_base = nullptr;
    std::size_t alloc_size = 0;
    if (!mem_alloc_.owning_allocation(dev_ptr, &alloc_base, &alloc_size)) {
        LOG_ERROR("acquire_child_memory_host_view: %p is not inside a tracked device allocation", dev_ptr);
        return nullptr;
    }
    const auto *end = static_cast<const unsigned char *>(dev_ptr) + bytes;
    if (end > static_cast<const unsigned char *>(alloc_base) + alloc_size) {
        LOG_ERROR(
            "acquire_child_memory_host_view: [%p, +%zu) overruns its allocation [%p, +%zu)", dev_ptr, bytes, alloc_base,
            alloc_size
        );
        return nullptr;
    }

    if (void *cached = child_memory_host_views_.lookup(alloc_base, dev_ptr); cached != nullptr) {
        return cached;
    }

    void *host_view = register_device_memory_to_host(alloc_base, alloc_size);
    if (host_view == nullptr) {
        return nullptr;
    }
    child_memory_host_views_.insert(alloc_base, alloc_size, host_view);
    LOG_INFO(
        "host-orch: mapped child-memory allocation %p (%zu bytes); %zu mapping(s), %llu bytes held", alloc_base,
        alloc_size, child_memory_host_views_.count(),
        static_cast<unsigned long long>(child_memory_host_views_.mapped_bytes())
    );
    return child_memory_host_views_.lookup(alloc_base, dev_ptr);
}

int DeviceRunnerBase::release_child_memory_host_views(simpler::DeviceReleaseOutcome *outcome_out) {
    simpler::DeviceReleaseOutcome local;
    const auto entries = child_memory_host_views_.take_all();
    for (size_t i = 0; i < entries.size(); ++i) {
        void *const alloc_base = entries[i];
        // A block whose last consumer could not be proven finished keeps its
        // mapping: unregistering returns the host range that covers the whole
        // allocation, and the bytes behind it may still be written. The record
        // is dropped either way, so nothing reaches this allocation again.
        if (workspace_.must_keep(alloc_base)) {
            std::size_t mapped = workspace_.block_bytes(alloc_base);
            workspace_.note_mapping_retained(alloc_base, mapped);
            continue;
        }
        if (!can_accept_run()) {
            (void)workspace_.note_mapping_unregister_failed(alloc_base);
            continue;
        }
        const int unmap_rc = unregister_device_memory_from_host(alloc_base);
        if (unmap_rc == 0) continue;
        // Still mapped, and this registry no longer names it. A managed block
        // is quarantined so that nothing — the sweep below, a later growth, or
        // a second close — releases storage a live host address still covers.
        // An unmanaged allocation keeps the behaviour it always had: the
        // allocator's finalize frees it regardless.
        if (workspace_.note_mapping_unregister_failed(alloc_base)) {
            LOG_ERROR(
                "release_child_memory_host_views: %p could not be unmapped; its workspace block is quarantined",
                alloc_base
            );
        }
        if (requires_device_reset(unmap_rc)) {
            (void)local.record(unmap_rc);
            note_device_unusable(unmap_rc);
        }
    }
    if (outcome_out != nullptr && local.has_reset()) (void)outcome_out->record(local.reset_error);
    return local.reset_error;
}

int DeviceRunnerBase::drop_child_memory_host_view(void *alloc_base) {
    if (alloc_base == nullptr) return 0;
    if (child_memory_host_views_.lookup(alloc_base, alloc_base) == nullptr) return 0;
    const int rc = unregister_device_memory_from_host(alloc_base);
    if (rc == 0) child_memory_host_views_.take(alloc_base);
    return rc;
}

namespace {
const char *workspace_refusal_text(WorkspaceManager::AcquireRefusal why) {
    switch (why) {
    case WorkspaceManager::AcquireRefusal::OverQuota:
        return "the configured workspace budget has no room for it";
    case WorkspaceManager::AcquireRefusal::Degraded:
        return "a workspace block's ownership is unprovable, so no new block is published";
    case WorkspaceManager::AcquireRefusal::BackendFailed:
        return "the device allocation failed";
    case WorkspaceManager::AcquireRefusal::Overflow:
        return "the request cannot be accounted without wrapping";
    case WorkspaceManager::AcquireRefusal::NotServing:
    case WorkspaceManager::AcquireRefusal::None:
        break;
    }
    return "this context is not serving workspace requests";
}

// The consumer this thread's workspace requests belong to. Thread-scoped so
// a prepared successor built on another thread cannot be charged to this one.
using WorkspacePrepareState = DeviceRunnerBase::WorkspacePrepareState;
simpler::ModuleThreadValue<WorkspacePrepareState *> workspace_selector;
WorkspacePrepareState *active_workspace_plan() { return workspace_selector.get(); }
const WorkspacePrepareState &workspace_prepare_state() {
    static const WorkspacePrepareState empty;
    return active_workspace_plan() != nullptr ? *active_workspace_plan() : empty;
}
int select_workspace_platform_rc(int acquire_rc, int release_rc) noexcept {
    if (acl_error_requires_device_reset(acquire_rc)) return acquire_rc;
    if (acl_error_requires_device_reset(release_rc)) return release_rc;
    return acquire_rc != 0 ? acquire_rc : release_rc;
}
}  // namespace

DeviceRunnerBase::PrepareWorkspaceScope::PrepareWorkspaceScope(
    uint32_t pipeline_slot, const WorkspaceManager::Run &run
) :
    previous_(active_workspace_plan()) {
    workspace_selector.set(&state_);
    set_run(pipeline_slot, run);
}
DeviceRunnerBase::PrepareWorkspaceScope::~PrepareWorkspaceScope() { workspace_selector.restore(previous_); }

void DeviceRunnerBase::PrepareWorkspaceScope::set_run(
    uint32_t pipeline_slot, const WorkspaceManager::Run &run, WorkspaceRun::RetirementOwner owner
) noexcept {
    state_.owner = owner;
    state_.run = run;
    state_.pipeline_slot = pipeline_slot;
    state_.region = WorkspaceManager::staging_region(pipeline_slot);
}
void DeviceRunnerBase::set_workspace_plan_region(const WorkspaceManager::RegionKey &region) noexcept {
    if (active_workspace_plan()) active_workspace_plan()->region = region;
}
void DeviceRunnerBase::set_workspace_plan_region_backing(void *backing) noexcept {
    if (active_workspace_plan()) active_workspace_plan()->region_backing = backing;
}

void *DeviceRunnerBase::arena_region_backing(uint32_t bank_id, std::size_t region_index) const {
    if (bank_id >= arena_banks_.size() || arena_banks_[bank_id] == nullptr) return nullptr;
    const ArenaBank &bank = *arena_banks_[bank_id];
    switch (static_cast<WorkspaceManager::ArenaRegion>(region_index)) {
    case WorkspaceManager::ArenaRegion::GmHeap:
        return bank.gm_heap->arena.raw_backing();
    case WorkspaceManager::ArenaRegion::GmSm:
        return bank.gm_sm->arena.raw_backing();
    case WorkspaceManager::ArenaRegion::RuntimePool:
        return bank.runtime_pool->arena.raw_backing();
    default:
        return nullptr;
    }
}

WorkspaceManager::RegionKey DeviceRunnerBase::workspace_plan_region() noexcept {
    return workspace_prepare_state().region;
}

void DeviceRunnerBase::record_workspace_claim(void *base, bool was_region_backing) {
    if (base == nullptr || !auto_admission_.enabled() || active_workspace_plan() == nullptr) return;
    AutoAdmissionState::record_claim({base, workspace_prepare_state().run, was_region_backing});
}

void DeviceRunnerBase::rollback_workspace_claims() { RunResourceGrowth(workspace_, auto_admission_).rollback_claims(); }

void DeviceRunnerBase::commit_workspace_claims() { AutoAdmissionState::commit_claims(); }

static uint32_t bank_for_region(const RegionBanks &banks, std::size_t region_index) {
    switch (region_index) {
    case 0:
        return banks.heap;
    case 1:
        return banks.sm;
    default:
        return banks.image;
    }
}

int DeviceRunnerBase::reclaim_after_refusal(uint32_t requesting_slot) {
    workspace_.detach_idle_execution_inputs();
    detach_idle_staging(requesting_slot);
    return reclaim_workspace_obsolete();
}

void DeviceRunnerBase::detach_idle_staging(uint32_t requesting_slot) {
    // An outstanding lease may outlive a decrease in the admission limit.
    std::vector<bool> reserved(temporary_storage_.size());
    {
        // As in reuse_staging, reservations and slot publications stay
        // stable while the ledger checks for outstanding readers.
        std::scoped_lock lock(native_run_mu_, prepared_storage_mutex_);
        for (const auto &reservation : native_run_reservations_) {
            if (reservation.owner) reserved[reservation.pipeline_slot] = true;
        }
        auto_admission_.trim_idle_staging(requesting_slot, reserved, [this](uint32_t slot) {
            auto &storage = *temporary_storage_[slot];
            if (!storage.base || storage.run_leases.load(std::memory_order_relaxed) != 0) return false;
            if (!workspace_.detach_idle_staging(slot, storage.base, storage.capacity)) return false;
            if (auto *cost = run_resource_costs_.find(slot)) *cost = RunResourceCost{};
            return true;
        });
    }
}

int DeviceRunnerBase::claim_growth_permission(uint32_t pipeline_slot, AutoAdmissionState::Phase phase) {
    if (!auto_admission_.enabled()) return 0;
    return RunResourceGrowth(workspace_, auto_admission_)
        .claim_permission(pipeline_slot, workspace_prepare_state().run, phase);
}

int DeviceRunnerBase::resolve_workspace_refusal(
    uint32_t pipeline_slot, AutoAdmissionState::Phase phase, std::size_t shortfall, GrowthAttempt outcome,
    WorkspaceManager::AcquireRefusal refusal_reason, int platform_rc, int fallback_rc, int release_rc
) {
    const int merged_rc = select_workspace_platform_rc(platform_rc, release_rc);
    if (requires_device_reset(merged_rc)) {
        note_device_unusable(merged_rc);
    }
    GrowthAttempt effective_outcome = outcome;
    if (!can_accept_run()) {
        effective_outcome = GrowthAttempt::Failed;
    } else if (release_rc != 0) {
        effective_outcome = GrowthAttempt::Degraded;
    }
    return RunResourceGrowth(workspace_, auto_admission_)
        .resolve_refusal(pipeline_slot, phase, shortfall, effective_outcome, refusal_reason, merged_rc, fallback_rc);
}

void DeviceRunnerBase::clear_workspace_plan_refusal() noexcept {
    if (auto *plan = active_workspace_plan()) {
        plan->last_refusal = WorkspaceManager::AcquireRefusal::None;
        plan->last_platform_rc = 0;
    }
}

void DeviceRunnerBase::set_prepare_plan(uint32_t slot, std::shared_ptr<void> plan) {
    if (slot >= auto_admission_.slots() || slot >= prepare_plans_.size()) return;
    auto_admission_.begin_plan(slot, workspace_prepare_state().run, AutoAdmissionState::Phase::Planned);
    auto_admission_.note_plan_stamped(slot);
    prepare_plans_[slot] = std::move(plan);
}

WorkspaceManager::Run DeviceRunnerBase::adopt_run_plan_attempt(
    uint32_t pipeline_slot, bool retain_fixed_plan, WorkspaceRun::RetirementOwner owner
) {
    if (retain_fixed_plan) auto_admission_.ensure_plan_slots(granted_run_resource_sets_);
    auto run = auto_admission_.adopt_plan_attempt(pipeline_slot);
    if (!run && workspace_.enabled()) run = std::make_shared<WorkspaceRun>(owner);
    return run;
}

void DeviceRunnerBase::release_attempt_refs(
    uint32_t pipeline_slot, const WorkspaceManager::Run &run, const void *wait_owner
) {
    if (auto_admission_.enabled()) rollback_workspace_claims();
    workspace_.release_unsubmitted_attempt_refs(run, get_prepare_plan(pipeline_slot) != nullptr);
    release_heap_lease(pipeline_slot);
    auto_admission_.note_attempt_refs_released(pipeline_slot, wait_owner);
}

void DeviceRunnerBase::note_run_resources_proven(uint32_t pipeline_slot) {
    if (auto_admission_.enabled()) {
        RunResourceCost cost;
        if (const RunResourceCost *recorded = run_resource_costs_.find(pipeline_slot); recorded != nullptr)
            cost = *recorded;
        auto_admission_.note_proven(pipeline_slot, cost);
        // The claims are the run's own references now.
        commit_workspace_claims();
    }
    prepare_plans_[pipeline_slot].reset();
    auto_admission_.end_plan(pipeline_slot);
}

int DeviceRunnerBase::abort_run_plan(uint32_t pipeline_slot, const void *wait_owner) {
    if (wait_owner == nullptr || pipeline_slot >= temporary_storage_.size()) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    // Serialize the handoff with try_reserve_native_run. Detach only the resources
    // this wait owned so a subsequent prepare can reuse the slot immediately.
    std::unique_lock<std::mutex> lock(native_run_mu_);
    if (!auto_admission_.waiting_for(pipeline_slot, wait_owner)) return 0;
    for (const auto &reservation : native_run_reservations_) {
        if (reservation.owner != nullptr && reservation.pipeline_slot == pipeline_slot)
            return PTO_RUNTIME_ERR_INVALID_STATE;
    }
    for (size_t i = 0; i < active_native_run_count_; ++i) {
        if (active_native_runs_[i].identity.pipeline_slot == pipeline_slot) return PTO_RUNTIME_ERR_INVALID_STATE;
    }
    auto graph = std::move(prepare_plans_[pipeline_slot]);
    const auto heap = take_heap_lease(pipeline_slot);
    const auto plan = auto_admission_.end_plan(pipeline_slot);
    if (plan.plan_stamped) invalidate_graph_staging(pipeline_slot);
    lock.unlock();

    workspace_.release_unsubmitted_attempt_refs(plan.run, false);
    if (heap.valid()) heap_pool_->release(heap);
    return 0;
}

void DeviceRunnerBase::rollback_run_plan(uint32_t pipeline_slot) {
    // The failed prepare still holds its native reservation. It can own heap
    // storage before a plan exists, and is the only owner of its thread's claims.
    const auto plan = auto_admission_.end_plan(pipeline_slot);
    if (auto_admission_.enabled() && plan.run && plan.run == workspace_prepare_state().run) rollback_workspace_claims();
    workspace_.release_unsubmitted_attempt_refs(plan.run, false);
    release_heap_lease(pipeline_slot);
    prepare_plans_[pipeline_slot].reset();
    if (plan.plan_stamped) invalidate_graph_staging(pipeline_slot);
}

int DeviceRunnerBase::reference_bank_arenas(RegionBanks banks, const ArenaRegionRequest *requests, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
        const DeviceArena *arena = requests[i].arena;
        // A region asked to hold nothing has no backing and no consumer. Its
        // previous block was reported detached by the transaction, so nothing
        // here has to speak for it.
        if (arena == nullptr || !arena->is_committed()) continue;
        const uint32_t bank = bank_for_region(banks, i);
        const WorkspaceManager::RegionKey region =
            WorkspaceManager::arena_region(bank, static_cast<WorkspaceManager::ArenaRegion>(i));
        // The ledger is keyed by what its own allocation callback handed over,
        // which is the raw block — `base()` is the forward-aligned address
        // inside it and is not the same value when the platform returns an
        // under-aligned pointer.
        void *const owned = arena->raw_backing();
        if (workspace_.reference(owned, workspace_prepare_state().run)) {
            // The transaction published every region before this ran, so this
            // address is what the region is using now: any earlier generation
            // of it becomes obsolete and its bytes become reclaimable once its
            // own consumers retire.
            workspace_.note_published(region, owned);
            continue;
        }
        // `reference` returns one bool for four conditions, so the refusal
        // names which one from state this class can already read. Without it a
        // refusal here says only that the region has a block the ledger will
        // not hand back, and not why.
        const char *why = "the workspace consumer could not be registered";
        if (!workspace_.owns(owned)) {
            why = "the ledger no longer holds it";
        } else if (workspace_.block_state(owned) == WorkspaceManager::BlockState::Quarantined) {
            why = "it is quarantined: a run that referenced it was destroyed without proving it finished";
        } else if (workspace_.block_state(owned) == WorkspaceManager::BlockState::ReleaseUnconfirmed) {
            why = "its release was attempted and the outcome is unconfirmed: ownership of the allocation is unknown";
        }
        LOG_ERROR(
            "setup_static_arena: bank %u region %s could not register this run as a consumer of %p: %s", bank,
            requests[i].name, owned, why
        );
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    return 0;
}

void *DeviceRunnerBase::acquire_arena_backing(std::size_t size) {
    clear_workspace_plan_refusal();
    if (!can_accept_run()) {
        if (auto *plan = active_workspace_plan()) {
            plan->last_refusal = WorkspaceManager::AcquireRefusal::NotServing;
        }
        return nullptr;
    }
    if (!workspace_.enabled()) {
        int status = 0;
        void *base = mem_alloc_.alloc(size, &status);
        if (status == 0 && base != nullptr) return base;
        if (base != nullptr) {
            if (requires_device_reset(status) || !can_accept_run()) {
                // Leave unpublished storage tracked in `mem_alloc_` for fatal
                // teardown/abandon instead of issuing `rtFree` on a poisoned device.
                if (requires_device_reset(status)) note_device_unusable(status);
                if (auto *plan = active_workspace_plan()) {
                    plan->last_refusal = requires_device_reset(status) ? WorkspaceManager::AcquireRefusal::Degraded :
                                                                         WorkspaceManager::AcquireRefusal::NotServing;
                    plan->last_platform_rc = status;
                }
                return nullptr;
            }
            const int free_rc = mem_alloc_.free(base);
            if (free_rc != 0) {
                LOG_ERROR(
                    "setup_static_arena: failed to release storage %p from failed allocation (%d -> free %d)", base,
                    status, free_rc
                );
                const int effective_rc = select_workspace_platform_rc(status, free_rc);
                if (requires_device_reset(effective_rc)) note_device_unusable(effective_rc);
                if (auto *plan = active_workspace_plan()) {
                    plan->last_refusal = WorkspaceManager::AcquireRefusal::Degraded;
                    plan->last_platform_rc = effective_rc;
                }
                return nullptr;
            }
        }
        if (requires_device_reset(status)) note_device_unusable(status);
        if (auto *plan = active_workspace_plan()) {
            plan->last_refusal = WorkspaceManager::AcquireRefusal::BackendFailed;
            plan->last_platform_rc = status;
        }
        return nullptr;
    }
    // Reserve the rollback-claim slot before acquiring device storage so
    // `record_workspace_claim` cannot throw `std::bad_alloc` after the ledger
    // has already published or referenced `base`.
    if (auto_admission_.enabled() && active_workspace_plan() != nullptr) {
        AutoAdmissionState::reserve_claims(1);
    }
    // Which region is asking is not in the callback's arguments, so the setup
    // that drives the arenas names it around each commit. Without that every
    // region of every bank would share one pool, and a growing GM heap could be
    // handed the block a still-attached shared-memory region is published at.
    const WorkspaceManager::RegionKey region = workspace_prepare_state().region;
    const WorkspaceManager::Run run = workspace_prepare_state().run;
    WorkspaceManager::AcquireRefusal why = WorkspaceManager::AcquireRefusal::None;
    int platform_rc = 0;
    int release_rc = 0;
    void *base = workspace_.acquire(region, run, size, &why, /*exact=*/false, &platform_rc, &release_rc);
    if (base == nullptr) {
        const int effective_rc = select_workspace_platform_rc(platform_rc, release_rc);
        if (requires_device_reset(effective_rc)) note_device_unusable(effective_rc);
        if (effective_rc != 0) {
            const char *name = acl_error_name(effective_rc);
            LOG_ERROR(
                "setup_static_arena: workspace refused %zu bytes for region %u/%u: %s (platform_rc=%d%s%s)", size,
                static_cast<unsigned>(region.domain), region.index, workspace_refusal_text(why), effective_rc,
                name ? " " : "", name ? name : ""
            );
        } else {
            LOG_ERROR(
                "setup_static_arena: workspace refused %zu bytes for region %u/%u: %s", size,
                static_cast<unsigned>(region.domain), region.index, workspace_refusal_text(why)
            );
        }
        if (auto *plan = active_workspace_plan()) {
            plan->last_refusal = why;
            plan->last_platform_rc = effective_rc;
        }
        return base;
    }
    // Recorded before the transaction can abandon it. A staged block the
    // transaction gives up keeps this plan's reference and its charge — the
    // arena's abort frees through this same callback, which does nothing for a
    // block the ledger owns — so without the record the only thing that could
    // recover it is the whole run retiring, which a plan that resumes never
    // does. Keep a defensive rollback guard in case claim recording still fails.
    const bool was_region_backing = base == workspace_prepare_state().region_backing;
    auto rollback_unrecorded_acquire = RAIIScopeGuard([&]() {
        (void)workspace_.release_ref(base, run, /*unpublish=*/!was_region_backing);
        if (!was_region_backing && can_accept_run() && workspace_.has_reclaimable_region(region)) {
            const int reclaim_rc = workspace_.reclaim_obsolete_region(region);
            if (requires_device_reset(reclaim_rc)) note_device_unusable(reclaim_rc);
        }
    });
    record_workspace_claim(base, was_region_backing);
    rollback_unrecorded_acquire.dismiss();
    return base;
}

void DeviceRunnerBase::note_arena_region_disposition(uint32_t arena_bank, ArenaRegionDisposition what, void *base) {
    if (!workspace_.enabled() || base == nullptr) return;
    if (!workspace_.note_unpublished(base)) return;
    const char *reason =
        what == ArenaRegionDisposition::StageAborted ? "its staging was aborted" : "its region now holds nothing";
    LOG_INFO(
        "setup_static_arena: bank %u gave up workspace block %p (%s); its bytes are reclaimable once its last "
        "consumer retires",
        arena_bank, base, reason
    );
}

int DeviceRunnerBase::release_arena_backing(void *p) noexcept {
    // A managed block is owned by the ledger, not by the arena that was using
    // it: the arena dropping its base is not permission to free, and the bytes
    // stay charged until the last run referencing them retires. An unmanaged
    // context frees unless the device is already unusable, in which case the
    // allocation stays tracked in `mem_alloc_` for fatal teardown/abandon.
    if (p == nullptr) return 0;
    try {
        if (workspace_.owns(p)) return 0;
        if (destroying_) {
            // Derived runner destructors have already finished, so virtual hooks
            // (`can_accept_run`, `mark_device_unusable`) must not be called here.
            if (device_unusable_observed_.load(std::memory_order_acquire)) return 0;
            const int rc = mem_alloc_.free(p);
            if (requires_device_reset(rc)) {
                device_unusable_observed_.store(true, std::memory_order_release);
                load_aicpu_op_.ForgetWithoutUnload();
                mem_alloc_.abandon_after_device_failure();
            }
            return rc;
        }
        if (!can_accept_run()) {
            device_unusable_observed_.store(true, std::memory_order_release);
            return 0;
        }
        const int rc = mem_alloc_.free(p);
        if (requires_device_reset(rc)) note_device_unusable(rc);
        return rc;
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

int DeviceRunnerBase::stage_workspace_management(std::uint64_t limit_bytes) {
    // Staging only: nothing is installed and nothing is allocated here, so a
    // context that never reaches `install_staged_workspace` is exactly the
    // context it was before. The mode this entry belongs to is not latched
    // yet, which is why the install is deferred rather than done here.
    return workspace_staging_.record(limit_bytes, workspace_.enabled());
}

void DeviceRunnerBase::clear_staged_workspace() noexcept { workspace_staging_.clear(); }

void DeviceRunnerBase::WorkspaceCloseErrors::record(int rc) noexcept {
    if (rc == 0) return;
    if (first == 0) first = rc;
    if (requires_device_reset(rc)) fatal = rc;
}

int DeviceRunnerBase::install_staged_workspace() {
    const WorkspaceStagingRequest::Install plan = workspace_staging_.plan();
    // Already on: keep the ledger exactly as it stands. Reconfiguring would
    // drop the quarantined and release-unconfirmed records this context holds
    // because nothing proved them safe, which is the opposite of what a
    // repeated initialization may do.
    if (workspace_.enabled()) return 0;
    WorkspaceManager::Backend backend{};
    backend.ctx = this;
    backend.acquire_with_status = [](void *ctx, std::size_t bytes) -> WorkspaceManager::AcquireResult {
        // Both ownership records exist before the device call: the ledger
        // reserved its node, and this reservation holds the allocator's lock
        // and its tracking node until the commit that follows. Passing `&status`
        // preserves both the raw platform status (e.g. explicit OOM) and any
        // non-null storage returned alongside an error so the ledger can free
        // or account for it immediately.
        auto *self = static_cast<DeviceRunnerBase *>(ctx);
        int status = 0;
        MemoryAllocator::Reservation res = self->mem_alloc_.begin_reservation();
        void *base = res.commit_alloc(bytes, &status);
        return {base, status};
    };
    backend.release = [](void *ctx, void *base, int *platform_rc) -> WorkspaceManager::ReleaseOutcome {
        auto *self = static_cast<DeviceRunnerBase *>(ctx);
        auto *errors = self->workspace_close_errors_;
        if (errors != nullptr && errors->fatal != 0) {
            if (platform_rc != nullptr) *platform_rc = PTO_RUNTIME_ERR_INVALID_STATE;
            return WorkspaceManager::ReleaseOutcome::FreeFailed;
        }
        // Unmap first, and only free what is proven unmapped. A host mapping
        // covers the whole allocation, so freeing bytes still behind one would
        // give the next allocation a range this process holds a live host
        // address over.
        //
        // The two failures are reported apart rather than collapsed into one
        // code, because their owners differ: a range still mapped can never be
        // freed, while a failed platform free is unmapped storage the platform
        // kept. Reported by return value and never by calling back into the
        // ledger, which holds its own lock across this call.
        if (!self->can_accept_run()) {
            if (errors != nullptr) errors->record(PTO_RUNTIME_ERR_INVALID_STATE);
            if (platform_rc != nullptr) *platform_rc = PTO_RUNTIME_ERR_INVALID_STATE;
            return WorkspaceManager::ReleaseOutcome::FreeFailed;
        }
        const int unmap_rc = self->drop_child_memory_host_view(base);
        if (unmap_rc != 0) {
            if (errors != nullptr) errors->record(unmap_rc);
            if (platform_rc != nullptr) *platform_rc = unmap_rc;
            return WorkspaceManager::ReleaseOutcome::StillMapped;
        }
        if (!self->can_accept_run()) {
            if (errors != nullptr) errors->record(PTO_RUNTIME_ERR_INVALID_STATE);
            if (platform_rc != nullptr) *platform_rc = PTO_RUNTIME_ERR_INVALID_STATE;
            return WorkspaceManager::ReleaseOutcome::FreeFailed;
        }
        const int free_rc = self->mem_alloc_.free(base);
        if (free_rc != 0) {
            if (errors != nullptr) errors->record(free_rc);
            if (platform_rc != nullptr) *platform_rc = free_rc;
            return WorkspaceManager::ReleaseOutcome::FreeFailed;
        }
        return WorkspaceManager::ReleaseOutcome::Freed;
    };
    if (!workspace_.configure(backend)) return PTO_RUNTIME_ERR_INVALID_STATE;
    if (plan == WorkspaceStagingRequest::Install::ManageWithLimit &&
        !workspace_.set_limit(workspace_staging_.limit_bytes())) {
        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    }
    return 0;
}

// Reclaim runs before bind's argument validation. An invalid request has no reuse hint.
static size_t
upcoming_staging_bytes(const ChipStorageTaskArgs *args, DeviceRunnerBase::RetainedStagingBytes retained_staging_bytes) {
    if (args == nullptr || args->tensor_count() < 0 || args->tensor_count() > CHIP_MAX_TENSOR_ARGS) return 0;
    for (int i = 0; i < args->tensor_count(); ++i) {
        const auto &tensor = args->tensor(i);
        if (tensor.transfer == TensorTransfer::H2D && !program_h2d_range_valid(tensor)) return 0;
    }
    return RetainedTempBump::allocation_bytes(
        retained_staging_bytes ? retained_staging_bytes(args) : packed_temp_bytes(args)
    );
}

int DeviceRunnerBase::reclaim_workspace_obsolete(
    uint32_t staging_slot, const ChipStorageTaskArgs *args, RetainedStagingBytes retained_staging_bytes
) {
    if (!can_accept_run()) return PTO_RUNTIME_ERR_INTERNAL;
    // Retired arena addresses must be detached before the ledger can release
    // their backing. This also returns their capacity before an input-staging
    // allocation can refuse a prepare that has not reached arena setup yet.
    const int retired_rc = reclaim_prepared_storage();
    if (retired_rc != 0) return retired_rc;
    if (!can_accept_run()) return PTO_RUNTIME_ERR_INTERNAL;
    // The caller owns proving this thread is attached; this only performs the
    // device releases the ledger has already decided are safe.
    if (!workspace_.enabled() || !workspace_.has_reclaimable()) return 0;
    const int rc = workspace_.reclaim_obsolete(staging_slot, upcoming_staging_bytes(args, retained_staging_bytes));
    if (requires_device_reset(rc)) note_device_unusable(rc);
    return rc;
}

bool DeviceRunnerBase::workspace_report(SimplerWorkspaceReport *out) const { return workspace_.report(out); }

int DeviceRunnerBase::detach_retained_temporary(uint32_t slot) {
    std::lock_guard<std::mutex> lock(prepared_storage_mutex_);
    if (!can_accept_run()) return PTO_RUNTIME_ERR_INTERNAL;
    auto &current = temporary_storage_[slot];
    if (current->run_leases.load(std::memory_order_relaxed) == 0) {
        current->backing.reset();
        return 0;
    }
    auto next = std::make_shared<PreparedRunResources::TemporaryStorage>();
    retired_temporary_storage_.reserve(retired_temporary_storage_.size() + 1);
    if (current->base != nullptr && workspace_.owns(current->base) && !current->backing) {
        current->backing = workspace_.retain_backing(current->base);
        if (!current->backing) return PTO_RUNTIME_ERR_INVALID_STATE;
    }
    retired_temporary_storage_.push_back(current);
    current = std::move(next);
    return 0;
}

void *DeviceRunnerBase::reuse_staging(
    uint32_t slot, WorkspaceManager::RegionKey target, size_t &capacity, void *exclude, void **deferred
) {
    if (!can_accept_run()) return nullptr;
    // The growth coordinator must settle the wait captured by a parked attempt
    // before a later phase can claim its token.
    if (auto_admission_.parked(slot) != AutoAdmissionState::Park::None) return nullptr;
    std::scoped_lock lock(native_run_mu_, prepared_storage_mutex_);
    if (!can_accept_run()) return nullptr;
    WorkspaceManager::RegionKey source;
    void *base = workspace_.reuse_staging(
        target, workspace_prepare_state().run, capacity, source,
        [&](uint32_t donor, void *candidate) {
            if (donor != slot &&
                std::any_of(native_run_reservations_.begin(), native_run_reservations_.end(), [donor](const auto &r) {
                    return r.owner && r.pipeline_slot == donor;
                }))
                return false;
            const auto &published = *temporary_storage_[donor];
            return published.base == candidate && published.run_leases.load(std::memory_order_relaxed) == 0;
        },
        exclude, deferred
    );
    const bool postponed = deferred && *deferred;
    if (source.domain == WorkspaceManager::Domain::HostStaging && (postponed || (base && !(source == target)))) {
        set_retained_temp_buffer(source.index, nullptr, 0);
        clear_run_resource_proof(source.index);
    }
    return base;
}

int DeviceRunnerBase::acquire_retained_temp(
    uint32_t pipeline_slot, std::size_t bytes, void **addr_out, std::size_t *size_out
) {
    if (addr_out == nullptr || size_out == nullptr) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    if (pipeline_slot >= temporary_storage_.size()) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    if (!can_accept_run()) return PTO_RUNTIME_ERR_INTERNAL;
    if (bytes != 0) {
        const int detach_rc = detach_retained_temporary(pipeline_slot);
        if (detach_rc != 0) return detach_rc;
    }
    {
        std::lock_guard<std::mutex> lock(prepared_storage_mutex_);
        if (!can_accept_run()) return PTO_RUNTIME_ERR_INTERNAL;
        *addr_out = temporary_storage_[pipeline_slot]->base;
        *size_out = temporary_storage_[pipeline_slot]->capacity;
    }
    if (bytes == 0 || bytes <= *size_out) {
        // A request the retained block already covers allocates nothing, but
        // this run is about to write and read it, so it registers as a consumer
        // anyway — otherwise a later growth would find no reference and treat
        // those bytes as free to overwrite.
        if (bytes != 0 && workspace_.enabled() && *addr_out != nullptr) {
            if (!workspace_.reference(*addr_out, workspace_prepare_state().run)) {
                LOG_ERROR(
                    "acquire_retained_temp: slot %u could not register this run as a consumer of %p", pipeline_slot,
                    *addr_out
                );
                return PTO_RUNTIME_ERR_INTERNAL;
            }
            auto_admission_.note_input_staging_held(pipeline_slot);
        }
        return 0;
    }

    if (!workspace_.enabled()) {
        // Allocate first. A failed allocation preserves the existing cache;
        // a failed free remains owned by retirement and is retried explicitly.
        std::unique_lock<std::mutex> lock(prepared_storage_mutex_);
        if (!can_accept_run()) return PTO_RUNTIME_ERR_INTERNAL;
        auto next = std::make_shared<PreparedRunResources::TemporaryStorage>();
        retired_temporary_storage_.reserve(retired_temporary_storage_.size() + 1);
        int alloc_rc = 0;
        void *allocated = mem_alloc_.alloc(bytes, &alloc_rc);
        if (requires_device_reset(alloc_rc)) {
            note_device_unusable(alloc_rc);
            return alloc_rc;
        }
        if (alloc_rc != 0) {
            if (allocated != nullptr && can_accept_run()) {
                const int free_rc = mem_alloc_.free(allocated);
                if (requires_device_reset(free_rc)) {
                    note_device_unusable(free_rc);
                    return free_rc;
                }
            }
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        if (allocated == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
        next->base = allocated;
        next->capacity = bytes;
        if (temporary_storage_[pipeline_slot]->base != nullptr)
            retired_temporary_storage_.push_back(temporary_storage_[pipeline_slot]);
        temporary_storage_[pipeline_slot] = std::move(next);
        *addr_out = temporary_storage_[pipeline_slot]->base;
        *size_out = bytes;
        lock.unlock();
        const int reclaim_rc = reclaim_prepared_storage();
        if (reclaim_rc != 0) return reclaim_rc;
        if (!can_accept_run()) return PTO_RUNTIME_ERR_INTERNAL;
        return 0;
    }

    const int rc =
        acquire_managed_staging(pipeline_slot, {WorkspaceManager::staging_region(pipeline_slot), bytes, addr_out});
    get_retained_temp_buffer(pipeline_slot, addr_out, size_out);
    return rc;
}

int DeviceRunnerBase::acquire_split_staging(
    uint32_t slot, std::size_t input_bytes, std::size_t retained_bytes, void **input, void **retained
) {
    if (input == nullptr || retained == nullptr || input_bytes == 0 || slot >= temporary_storage_.size())
        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    if (!can_accept_run()) return PTO_RUNTIME_ERR_INTERNAL;
    if (!workspace_.enabled() || !workspace_prepare_state().run) return PTO_RUNTIME_ERR_INVALID_STATE;

    *retained = nullptr;
    if (retained_bytes != 0) {
        if (const int rc = detach_retained_temporary(slot); rc != 0) return rc;
    }
    StagingRequest larger{WorkspaceManager::execution_input_region(), input_bytes, input};
    StagingRequest smaller{WorkspaceManager::staging_region(slot), retained_bytes, retained};
    if (smaller.bytes > larger.bytes) std::swap(larger, smaller);
    // An exact hit can be pinned immediately. With an oversized hit, obtain
    // the peer first: if both cannot fit, the allocator may reclaim the excess.
    void *deferred = nullptr;
    if (const int rc = acquire_managed_staging(slot, larger, nullptr, smaller.bytes ? &deferred : nullptr); rc != 0)
        return rc;
    if (smaller.bytes != 0) {
        if (const int rc = acquire_managed_staging(slot, smaller, deferred); rc != 0) return rc;
    }
    return deferred ? acquire_managed_staging(slot, larger) : 0;
}

int DeviceRunnerBase::acquire_managed_staging(uint32_t slot, StagingRequest request, void *exclude, void **deferred) {
    size_t capacity = request.bytes;
    void *base = reuse_staging(slot, request.region, capacity, exclude, deferred);
    if (deferred && *deferred) return 0;
    if (!base) {
        const int rc = grow_staging(slot, request.region, request.bytes, &base);
        if (rc != 0) return rc;
    }
    if (request.region.domain == WorkspaceManager::Domain::HostStaging) {
        auto_admission_.note_input_staging_held(slot);
        set_retained_temp_buffer(slot, base, capacity);
        workspace_.note_published(request.region, base);
    }
    *request.address = base;
    return 0;
}

int DeviceRunnerBase::grow_staging(
    uint32_t pipeline_slot, WorkspaceManager::RegionKey region, std::size_t bytes, void **addr_out
) {
    if (!can_accept_run()) return PTO_RUNTIME_ERR_INTERNAL;
    // Host tensor staging is the first device storage a prepare takes, so the
    // growth permission is claimed here rather than at the regions below: a
    // plan that grows its inputs and then its regions is one grower, and
    // without this gate the earliest allocation of all would bypass it.
    const int permission = claim_growth_permission(pipeline_slot, AutoAdmissionState::Phase::Staging);
    if (permission != 0) return permission;
    WorkspaceManager::AcquireRefusal why = WorkspaceManager::AcquireRefusal::None;
    int platform_rc = 0;
    int staging_release_rc = 0;
    void *grown = nullptr;
    const auto allocate = [&] {
        why = WorkspaceManager::AcquireRefusal::None;
        platform_rc = 0;
        int release_rc = 0;
        grown = workspace_.acquire(
            region, workspace_prepare_state().run, bytes, &why, /*exact=*/true, &platform_rc, &release_rc
        );
        staging_release_rc = select_workspace_platform_rc(staging_release_rc, release_rc);
        const int effective_rc = select_workspace_platform_rc(platform_rc, release_rc);
        platform_rc = effective_rc;
        if (requires_device_reset(effective_rc)) note_device_unusable(effective_rc);
        return grown ? GrowthAttempt::Served : classify_growth_refusal(why, effective_rc);
    };
    bool may_yield_retained = true;
    int retry_reclaim_rc = 0;
    const GrowthAttempt outcome = grow_with_one_retry(
        pipeline_slot, /*rollback_before_retry=*/false,
        [&] {
            const auto result = allocate();
            if (!may_yield_retained || result != GrowthAttempt::Refused) return result;
            may_yield_retained = false;
            // Fixed grants only reclaim staging for a staging request. An earlier run
            // may already have returned its slot before its result is observed.
            if (!auto_admission_.enabled()) detach_idle_staging(pipeline_slot);
            {
                std::lock_guard<std::mutex> lock(prepared_storage_mutex_);
                auto &old = *temporary_storage_[pipeline_slot];
                if (old.run_leases.load(std::memory_order_relaxed) != 0) return result;
                const auto rc = workspace_.release_idle_staging(pipeline_slot, old.base, old.capacity);
                if (!rc.has_value()) return result;
                clear_run_resource_proof(pipeline_slot);
                if (*rc != 0) {
                    staging_release_rc = select_workspace_platform_rc(staging_release_rc, *rc);
                    if (!requires_device_reset(platform_rc)) platform_rc = *rc;
                    if (requires_device_reset(platform_rc)) note_device_unusable(platform_rc);
                    return GrowthAttempt::Degraded;
                }
            }
            // Automatic admission tries the local bytes before trimming another slot.
            return auto_admission_.enabled() ? allocate() : GrowthAttempt::SpaceReturned;
        },
        &retry_reclaim_rc
    );
    const int combined_release_rc = select_workspace_platform_rc(staging_release_rc, retry_reclaim_rc);
    if (retry_reclaim_rc != 0 && !requires_device_reset(platform_rc)) {
        platform_rc = retry_reclaim_rc;
    }
    if (grown == nullptr) {
        if (outcome == GrowthAttempt::Degraded) why = WorkspaceManager::AcquireRefusal::Degraded;
        if (platform_rc != 0) {
            const char *name = acl_error_name(platform_rc);
            LOG_ERROR(
                "workspace refused %zu staging bytes for slot %u: %s (platform_rc=%d%s%s)", bytes, pipeline_slot,
                workspace_refusal_text(why), platform_rc, name ? " " : "", name ? name : ""
            );
        } else {
            LOG_ERROR(
                "workspace refused %zu staging bytes for slot %u: %s", bytes, pipeline_slot, workspace_refusal_text(why)
            );
        }
        const int refusal = resolve_workspace_refusal(
            pipeline_slot, AutoAdmissionState::Phase::Staging, bytes, outcome, why, platform_rc,
            PTO_RUNTIME_ERR_INTERNAL, combined_release_rc
        );
        if (refusal == SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE &&
            auto_admission_.proven_cost(pipeline_slot).held_retained_staging &&
            !temporary_storage_[pipeline_slot]->base)
            clear_run_resource_proof(pipeline_slot);
        return refusal;
    }
    *addr_out = grown;
    return 0;
}

int DeviceRunnerBase::copy_to_device(void *dev_ptr, const void *host_ptr, std::size_t bytes) {
    const int rc = rtMemcpy(dev_ptr, bytes, host_ptr, bytes, RT_MEMCPY_HOST_TO_DEVICE);
    if (requires_device_reset(rc)) note_device_unusable(rc);
    return rc;
}

int DeviceRunnerBase::copy_from_device(void *host_ptr, const void *dev_ptr, std::size_t bytes) {
    const int rc = rtMemcpy(host_ptr, bytes, dev_ptr, bytes, RT_MEMCPY_DEVICE_TO_HOST);
    if (requires_device_reset(rc)) note_device_unusable(rc);
    return rc;
}

int DeviceRunnerBase::device_memset(void *dev_ptr, int value, std::size_t bytes) {
    return aclrtMemset(dev_ptr, bytes, value, bytes);
}

void DeviceRunnerBase::get_retained_temp_buffer(uint32_t pipeline_slot, void **addr, size_t *size) {
    if (pipeline_slot >= temporary_storage_.size()) {
        if (addr != nullptr) *addr = nullptr;
        if (size != nullptr) *size = 0;
        return;
    }
    if (addr != nullptr) *addr = temporary_storage_[pipeline_slot]->base;
    if (size != nullptr) *size = temporary_storage_[pipeline_slot]->capacity;
}

void DeviceRunnerBase::set_retained_temp_buffer(uint32_t pipeline_slot, void *addr, size_t size) {
    if (pipeline_slot >= temporary_storage_.size()) return;
    temporary_storage_[pipeline_slot]->base = addr;
    temporary_storage_[pipeline_slot]->capacity = size;
}

int DeviceRunnerBase::acquire_graph_staging(
    uint32_t pipeline_slot, size_t bytes, size_t alignment, void **staging_out
) {
    if (staging_out == nullptr) return -1;
    *staging_out = nullptr;
    if (pipeline_slot >= graph_staging_.size() || bytes == 0 || alignment == 0 || (alignment & (alignment - 1)) != 0) {
        return -1;
    }
    // A byte vector's storage is aligned for every type with fundamental
    // alignment, which is what a Graph section asks for
    // (GRAPH_IMAGE_OBJECT_ALIGN); a request past that has no home here.
    if (alignment > alignof(std::max_align_t)) return -1;
    std::vector<std::byte> &staging = graph_staging_[pipeline_slot].bytes;
    // Grow-only and content-preserving: the recorders have already built their
    // objects into this block's prefix at the offsets they claimed, and this
    // call is where the bind extends it to cover the ones it has to copy in.
    // resize() is what keeps that prefix; a fresh allocation would lose it.
    if (staging.size() < bytes) staging.resize(bytes);
    *staging_out = staging.data();
    return 0;
}

int DeviceRunnerBase::stage_launch_metadata(
    uint32_t pipeline_slot, const HostMetadataRegion *regions, size_t count, std::vector<HbgImageReference> *owner
) {
    if (pipeline_slot >= submission_storage_.size()) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    auto &slot = submission_storage_[pipeline_slot]->args;
    std::shared_ptr<const RuntimeImageStorage> image_owner;
    if (regions != nullptr && pipeline_slot < run_image_stagings_.size()) {
        const auto &staging = run_image_stagings_[pipeline_slot];
        if (staging) {
            for (size_t i = 0; i < count; ++i) {
                if (regions[i].execution_image) {
                    if (staging->holds_image(regions[i].host_source, regions[i].bytes)) image_owner = staging;
                    break;
                }
            }
        }
    }
    std::array<std::shared_ptr<const AlignedImageStorage>, 2> prerequisite_owners{};
    size_t prerequisite_owner_count = 0;
    if (regions != nullptr && pipeline_slot < scheduler_state_storage_.size()) {
        std::lock_guard<std::mutex> storage_lock(prepared_storage_mutex_);
        const auto &sched = scheduler_state_storage_[pipeline_slot];
        if (sched.execution.host) prerequisite_owners[prerequisite_owner_count++] = sched.execution.host;
        if (sched.profiling.host) prerequisite_owners[prerequisite_owner_count++] = sched.profiling.host;
    }
    return slot.staged_launch_metadata.prepare(
        regions, count, true, owner, std::move(image_owner), prerequisite_owners.data(), prerequisite_owner_count
    );
}

int DeviceRunnerBase::publish_graph_section(
    uint32_t pipeline_slot, const void *bytes, size_t length, uint32_t *source_out, uint64_t *base_out
) {
    if (source_out != nullptr) *source_out = static_cast<uint32_t>(GraphSectionSource::None);
    if (base_out != nullptr) *base_out = 0;
    if (bytes == nullptr || length == 0) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    if (pipeline_slot >= submission_storage_.size()) return PTO_RUNTIME_ERR_INTERNAL;
    const int rc = stage_graph_section(submission_storage_[pipeline_slot]->args, bytes, length);
    if (rc != 0) return rc;
    // No base: the section is the tail of each launched AICPU thread's own copy
    // of the package, so there is no one address to publish.
    if (source_out != nullptr) *source_out = static_cast<uint32_t>(GraphSectionSource::LaunchEnvelope);
    return 0;
}

void DeviceRunnerBase::get_graph_staging(uint32_t pipeline_slot, void **addr, size_t *size) {
    if (addr != nullptr) *addr = nullptr;
    if (size != nullptr) *size = 0;
    if (pipeline_slot >= graph_staging_.size()) return;
    std::vector<std::byte> &staging = graph_staging_[pipeline_slot].bytes;
    if (staging.empty()) return;
    if (addr != nullptr) *addr = staging.data();
    if (size != nullptr) *size = staging.size();
}

int DeviceRunnerBase::acquire_scheduler_state_storage(
    uint32_t pipeline_slot, size_t bytes, size_t alignment, void **device_out, void **host_out,
    SchedulerStorageKind kind, std::shared_ptr<void> *sample_owner
) {
    if (device_out != nullptr) *device_out = nullptr;
    if (host_out != nullptr) *host_out = nullptr;
    if (pipeline_slot >= scheduler_state_storage_.size()) return -1;
    // A runner that cannot accept a run is one whose device generation is
    // quarantined, so the previous writer of this slot's storage was never
    // proven stopped and the storage is not handed back for overwriting.
    if (!can_accept_run()) {
        LOG_ERROR("scheduler-state storage: refusing slot %u on a runner that cannot accept a run", pipeline_slot);
        return -1;
    }

    const bool own_sample = sample_owner != nullptr;
    if (own_sample) {
        std::unique_lock<std::mutex> lock(calendar_feedback_mutex_, std::try_to_lock);
        if (!lock || !can_start_calendar_feedback_locked()) return -1;
    }
    std::lock_guard<std::mutex> storage_lock(prepared_storage_mutex_);
    if (!can_accept_run()) {
        LOG_ERROR("scheduler-state storage: refusing slot %u on a runner that cannot accept a run", pipeline_slot);
        return -1;
    }
    auto &slot = scheduler_state_storage_[pipeline_slot];
    auto &bind = kind == SchedulerStorageKind::Profiling ? slot.profiling : slot.execution;
    void *host = nullptr;
    if (device_out == nullptr || host_out == nullptr) return -1;
    if (bytes == 0 || alignment == 0 || (alignment & (alignment - 1)) != 0 || bytes > SIZE_MAX - (alignment - 1))
        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    int pinned_free_rc = 0;
    auto free_pinned_host = [this, &pinned_free_rc](void *ptr) -> int {
        if (!can_accept_run()) {
            if (pinned_free_rc == 0) pinned_free_rc = PTO_RUNTIME_ERR_INVALID_STATE;
            return PTO_RUNTIME_ERR_INVALID_STATE;
        }
        const int rc = static_cast<int>(rtFreeHost(ptr));
        if (rc != 0 && (pinned_free_rc == 0 || requires_device_reset(rc))) pinned_free_rc = rc;
        return rc;
    };
    // Preserve an existing unpinned host buffer across an unpinned->pinned upgrade
    // attempt until device allocation succeeds: optional calendar sample acquisition
    // falls back to the caller's prior host_base on device failure.
    std::shared_ptr<AlignedImageStorage> saved_unpinned;
    if (kind == SchedulerStorageKind::Execution && !execution_mode_latch().is_kernel() && bind.host &&
        !bind.host->is_pinned()) {
        saved_unpinned = std::move(bind.host);
    }
    struct UnpinnedRestoreGuard {
        DeviceRunnerBase &runner;
        std::shared_ptr<AlignedImageStorage> &target;
        std::shared_ptr<AlignedImageStorage> &saved;
        std::vector<std::shared_ptr<AlignedImageStorage>> &retired;
        int (*free_fn)(void *);
        int restore() noexcept {
            if (!saved) return 0;
            int restore_rc = 0;
            if (target && target->is_pinned()) {
                if (!runner.can_accept_run()) {
                    // acquire_pinned_image pre-reserved +2 slots before allocating.
                    retired.push_back(std::move(target));
                    restore_rc = PTO_RUNTIME_ERR_INVALID_STATE;
                } else {
                    const int rc = target->release_pinned(free_fn);
                    if (rc != 0) {
                        if (requires_device_reset(rc)) runner.note_device_unusable(rc);
                        retired.push_back(std::move(target));
                        restore_rc = rc;
                    }
                }
            }
            target = std::move(saved);
            return restore_rc;
        }
        ~UnpinnedRestoreGuard() noexcept { (void)restore(); }
    } restore_unpinned{*this, bind.host, saved_unpinned, retired_pinned_host_storage_, +[](void *ptr) {
                           return static_cast<int>(rtFreeHost(ptr));
                       }};
    int host_rc = -1;
    bool cleanup_failed = false;
    if (kind == SchedulerStorageKind::Execution && !execution_mode_latch().is_kernel()) {
        host_rc = PreparedRunResources::acquire_pinned_image(
            bind.host, retired_pinned_host_storage_, bytes, alignment,
            [](void **ptr, size_t raw_bytes) {
                return static_cast<int>(rtMallocHost(ptr, raw_bytes, 0));
            },
            free_pinned_host, &host, &cleanup_failed
        );
        if (requires_device_reset(pinned_free_rc)) {
            note_device_unusable(pinned_free_rc);
            return pinned_free_rc;
        }
        if (requires_device_reset(host_rc)) {
            note_device_unusable(host_rc);
            return host_rc;
        }
        if (host_rc != 0 && cleanup_failed) {
            LOG_ERROR(
                "scheduler-state storage: slot %u failed to free pinned candidate after allocation failure (%d); "
                "retained for teardown retry",
                pipeline_slot, host_rc
            );
            const int restore_rc = restore_unpinned.restore();
            return (requires_device_reset(restore_rc) || restore_rc == PTO_RUNTIME_ERR_INVALID_STATE) ? restore_rc :
                                                                                                        host_rc;
        }
        if (!can_accept_run()) return host_rc != 0 ? host_rc : PTO_RUNTIME_ERR_INVALID_STATE;
    }
    if (host_rc != 0) {
        if (saved_unpinned) {
            bind.host = std::move(saved_unpinned);
        } else if (bind.host && bind.host->is_pinned()) {
            retired_pinned_host_storage_.reserve(retired_pinned_host_storage_.size() + 1);
            retired_pinned_host_storage_.push_back(std::move(bind.host));
        }
        host_rc = PreparedRunResources::acquire_image(bind.host, bytes, alignment, &host);
    }
    if (host_rc != 0) return -1;
    std::shared_ptr<RetainedSchedulerStorage> reported_storage;
    const bool private_generation = own_sample || kind == SchedulerStorageKind::Profiling;
    auto &storage = private_generation ? reported_storage : shared_scheduler_state_;
    if (private_generation) retired_prepared_schedulers_.reserve(retired_prepared_schedulers_.size() + 1);
    int alloc_rc = 0;
    int free_rc = 0;
    const RetainedSchedulerStorage::Status status = PreparedRunResources::acquire_scheduler(
        storage, retired_prepared_schedulers_, bytes, alignment,
        [this, &alloc_rc, &free_rc](size_t raw_bytes) -> void * {
            // The tracking slot is taken before the device allocation, so the
            // bookkeeping that follows a successful one cannot fail or throw
            // and leave an untracked block behind.
            void *ptr = nullptr;
            {
                MemoryAllocator::Reservation reservation = mem_alloc_.begin_reservation();
                ptr = reservation.commit_alloc(raw_bytes, &alloc_rc);
            }
            if (alloc_rc == 0) return ptr;
            if (ptr != nullptr && !requires_device_reset(alloc_rc) && can_accept_run()) {
                const int rc = mem_alloc_.free(ptr);
                if (rc != 0 && (free_rc == 0 || requires_device_reset(rc))) free_rc = rc;
            }
            return nullptr;
        },
        [this, &free_rc](void *ptr) -> int {
            if (!can_accept_run()) {
                if (free_rc == 0) free_rc = PTO_RUNTIME_ERR_INVALID_STATE;
                return PTO_RUNTIME_ERR_INVALID_STATE;
            }
            const int rc = mem_alloc_.free(ptr);
            if (rc != 0 && (free_rc == 0 || requires_device_reset(rc))) free_rc = rc;
            return rc;
        },
        device_out
    );
    if (requires_device_reset(free_rc)) {
        if (status == RetainedSchedulerStorage::Status::Ok && private_generation) {
            retired_prepared_schedulers_.push_back(storage);
        }
        *device_out = nullptr;
        note_device_unusable(free_rc);
        return free_rc;
    }
    if (!can_accept_run()) {
        if (status == RetainedSchedulerStorage::Status::Ok && private_generation) {
            retired_prepared_schedulers_.push_back(storage);
        }
        *device_out = nullptr;
        return requires_device_reset(alloc_rc) ? alloc_rc : PTO_RUNTIME_ERR_INVALID_STATE;
    }
    if (requires_device_reset(alloc_rc)) {
        *device_out = nullptr;
        note_device_unusable(alloc_rc);
        return alloc_rc;
    }
    if (status == RetainedSchedulerStorage::Status::Ok) {
        saved_unpinned.reset();
        if (private_generation) retired_prepared_schedulers_.push_back(storage);
        if (own_sample) *sample_owner = storage;
        bind.device = storage;
        *host_out = host;
        // A failed free leaves the superseded block tracked until teardown.
        void *held = storage->held_after_failed_release();
        if (held != nullptr) {
            LOG_WARN("scheduler-state storage: retained device block %p after failed release", held);
        }
        return 0;
    }
    LOG_ERROR(
        "scheduler-state storage: slot %u cannot serve %zu bytes (alignment %zu): status %u", pipeline_slot, bytes,
        alignment, static_cast<uint32_t>(status)
    );
    const int restore_rc = restore_unpinned.restore();
    if (requires_device_reset(restore_rc) || restore_rc == PTO_RUNTIME_ERR_INVALID_STATE) return restore_rc;
    return -1;
}

int DeviceRunnerBase::reserve_calendar_sample(
    uint32_t slot, size_t bytes, void **device, std::shared_ptr<void> &owner
) {
    if (!can_accept_run() || slot >= scheduler_state_storage_.size()) return PTO_RUNTIME_ERR_INVALID_STATE;
    size_t device_capacity{};
    const int rc = calendar_samples_.reserve(
        bytes, device, device_capacity, owner, mem_alloc_, scheduler_state_storage_.size(),
        timeout_config_.stream_sync_timeout_ms
    );
    if (rc == 0) scheduler_state_storage_[slot].sample = {*device, bytes, device_capacity};
    else if (requires_device_reset(rc)) note_device_unusable(rc);
    return rc;
}

bool DeviceRunnerBase::can_start_calendar_feedback_locked() const {
    return can_accept_run() && (!calendar_feedback_.valid() ||
                                calendar_feedback_.wait_for(std::chrono::seconds(0)) == std::future_status::ready);
}

// One optional training job per runner. A second cold key can retry on its next miss.
void DeviceRunnerBase::submit_calendar_feedback(std::function<void()> feedback) {
    std::unique_lock<std::mutex> lock(calendar_feedback_mutex_, std::try_to_lock);
    if (!lock || !can_start_calendar_feedback_locked()) return;
    aclrtContext context = nullptr;
    const int rc = aclrtGetCurrentContext(&context);
    if (rc != ACL_SUCCESS || context == nullptr) {
        LOG_WARN("A5 calendar: could not get feedback context: %d", rc);
        return;
    }
    calendar_feedback_ = std::async(std::launch::async, [context, feedback = std::move(feedback)]() mutable {
        // Drop the sample storage as soon as the job ends, even if no further cold call observes the future.
        auto work = std::move(feedback);
        const int rc = aclrtSetCurrentContext(context);
        if (rc != ACL_SUCCESS) {
            LOG_WARN("A5 calendar: could not enter feedback context: %d", rc);
            return;
        }
        try {
            work();
        } catch (const std::exception &error) {
            LOG_WARN("A5 calendar: feedback failed: %s", error.what());
        }
    });
}

void DeviceRunnerBase::drain_calendar_feedback() {
    std::lock_guard<std::mutex> lock(calendar_feedback_mutex_);
    if (calendar_feedback_.valid()) calendar_feedback_.wait();
}

int DeviceRunnerBase::allocate_program_input(size_t bytes, size_t alignment, std::shared_ptr<void> &out) {
    if (bytes == 0 || alignment == 0 || (alignment & (alignment - 1)) != 0 || bytes > SIZE_MAX - (alignment - 1))
        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    if (execution_mode_latch().is_kernel() || !accepts_new_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
    std::lock_guard<std::mutex> lock(prepared_storage_mutex_);
    if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
    const size_t needed = bytes + alignment - 1;
    auto available = program_input_storage_.end();
    for (auto it = program_input_storage_.begin(); it != program_input_storage_.end(); ++it) {
        if (it->use_count() > 1) continue;
        if (*it && (*it)->pinned_capacity >= needed) {
            void *ptr = nullptr;
            const int rc = (*it)->view_pinned(bytes, alignment, &ptr);
            if (rc == 0) out = std::shared_ptr<void>(*it, ptr);
            return rc;
        }
        available = it;
    }
    // Only a cold allocation needs an attached device thread.
    if (const int rc = enter_run_thread(); rc != 0) return rc;
    auto &storage = available == program_input_storage_.end() ? program_input_storage_.emplace_back() : *available;
    void *ptr = nullptr;
    bool cleanup_failed = false;
    auto free_pinned_host = [this](void *raw) -> int {
        if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
        return static_cast<int>(rtFreeHost(raw));
    };
    auto acquire = [&] {
        return PreparedRunResources::acquire_pinned_image(
            storage, retired_pinned_host_storage_, bytes, alignment, allocate_rt_pinned_host, free_pinned_host, &ptr,
            &cleanup_failed
        );
    };
    int rc = acquire();
    if (requires_device_reset(rc)) {
        note_device_unusable(rc);
        return rc;
    }
    if (rc == 0 && !can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
    if (rc == ACL_ERROR_RT_MEMORY_ALLOCATION && !cleanup_failed) {
        bool reclaimed = false;
        if (const int free_rc = reclaim_idle_transfers_locked(reclaimed); free_rc != 0) {
            if (requires_device_reset(free_rc)) note_device_unusable(free_rc);
            return free_rc;
        }
        if (reclaimed) {
            if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
            rc = acquire();
            if (requires_device_reset(rc)) {
                note_device_unusable(rc);
                return rc;
            }
            if (rc == 0 && !can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
        }
    }
    if (rc == 0) out = std::shared_ptr<void>(storage, ptr);
    return rc;
}

void DeviceRunnerBase::attach_program_input_pool(void *base, size_t bytes, int (*unregister_pool)(void *)) {
    if (!base || !bytes || !unregister_pool || reinterpret_cast<uintptr_t>(base) > UINTPTR_MAX - bytes)
        throw std::invalid_argument("invalid Program input pool");
    std::lock_guard<std::mutex> lock(prepared_storage_mutex_);
    if (program_input_pool_) throw std::logic_error("Program input pool already attached");
    // The Worker owns the mapping. Only the runner may unregister it after drain.
    program_input_pool_ = std::shared_ptr<void>(base, [](void *) {});
    program_input_pool_bytes_ = bytes;
    unregister_program_pool_ = unregister_pool;
}

std::shared_ptr<const void> DeviceRunnerBase::retain_program_input(const void *src, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(src);
    std::lock_guard<std::mutex> lock(prepared_storage_mutex_);
    const auto pool = reinterpret_cast<uintptr_t>(program_input_pool_.get());
    if (pool && address >= pool && bytes <= program_input_pool_bytes_ &&
        address - pool <= program_input_pool_bytes_ - bytes)
        return std::shared_ptr<const void>(program_input_pool_, src);
    for (const auto &storage : program_input_storage_) {
        if (!storage || storage.use_count() == 1 || bytes > storage->pinned_capacity) continue;
        const auto base = reinterpret_cast<uintptr_t>(storage->pinned_storage);
        if (address >= base && address - base <= storage->pinned_capacity - bytes)
            return std::shared_ptr<const void>(storage, src);
    }
    return {};
}

int DeviceRunnerBase::acquire_host_transfer_staging(
    uint32_t pipeline_slot, std::size_t bytes, std::size_t alignment, void **host_out
) {
    if (host_out == nullptr) return -1;
    *host_out = nullptr;
    if (pipeline_slot >= host_transfer_staging_.size() || !can_accept_run() || execution_mode_latch().is_kernel()) {
        return -1;
    }
    constexpr size_t kMaxPinnedTransferStagingBytes = 16u * 1024u * 1024u;
    constexpr size_t kMaxPinnedTransferAlignment = 4096u;
    if (bytes == 0 || bytes > kMaxPinnedTransferStagingBytes || alignment == 0 ||
        alignment > kMaxPinnedTransferAlignment || (alignment & (alignment - 1)) != 0) {
        return -1;
    }
    std::lock_guard<std::mutex> storage_lock(prepared_storage_mutex_);
    if (!can_accept_run()) return -1;
    auto &slot = host_transfer_staging_[pipeline_slot];
    if (!slot.checked_out || slot.checked_out->exchange(true, std::memory_order_acq_rel)) {
        return -1;
    }
    struct CheckoutRollback {
        std::atomic<bool> *flag;
        ~CheckoutRollback() noexcept {
            if (flag != nullptr) flag->store(false, std::memory_order_release);
        }
    } rollback{slot.checked_out.get()};
    const int rc = acquire_transfer_storage_locked(pipeline_slot, bytes, alignment, host_out);
    if (rc == 0) rollback.flag = nullptr;
    return rc;
}

int DeviceRunnerBase::reclaim_idle_transfers_locked(bool &reclaimed) {
    reclaimed = false;
    if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
    auto reclaim = [&](std::shared_ptr<AlignedImageStorage> &cache) -> int {
        if (!cache || !cache->is_pinned() || cache.use_count() != 1) return 0;
        if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
        // Keep a failed free reachable for teardown, but never reuse that block.
        if (!reclaimed) {
            try {
                retired_pinned_host_storage_.reserve(retired_pinned_host_storage_.size() + 1);
            } catch (...) {
                return PTO_RUNTIME_ERR_INTERNAL;
            }
        }
        const int rc = cache->release_pinned([](void *ptr) {
            return static_cast<int>(rtFreeHost(ptr));
        });
        if (rc != 0) {
            if (requires_device_reset(rc)) note_device_unusable(rc);
            retired_pinned_host_storage_.push_back(std::move(cache));
            return rc;
        }
        cache.reset();
        reclaimed = true;
        if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
        return 0;
    };
    for (auto &storage : program_input_storage_) {
        if (int rc = reclaim(storage); rc != 0) return rc;
    }
    // Synchronous copies borrow under checked_out. In-flight DMA retains a shared owner.
    for (auto &slot : host_transfer_staging_) {
        if (!slot.checked_out || slot.checked_out->load(std::memory_order_acquire)) continue;
        if (int rc = reclaim(slot.storage); rc != 0) return rc;
    }
    if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
    return calendar_samples_.reclaim_idle_host(reclaimed);
}

int DeviceRunnerBase::allocate_required_pinned_host(void **ptr, size_t bytes, int (*allocate)(void **, size_t)) {
    if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
    int rc = allocate(ptr, bytes);
    if (requires_device_reset(rc)) {
        note_device_unusable(rc);
        return rc;
    }
    if (rc != ACL_ERROR_RT_MEMORY_ALLOCATION || *ptr != nullptr) return rc;
    bool reclaimed = false;
    {
        std::lock_guard<std::mutex> lock(prepared_storage_mutex_);
        const int free_rc = reclaim_idle_transfers_locked(reclaimed);
        if (free_rc != 0) {
            if (requires_device_reset(free_rc)) note_device_unusable(free_rc);
            return free_rc;
        }
    }
    if (!reclaimed) return rc;
    if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
    rc = allocate(ptr, bytes);
    if (requires_device_reset(rc)) note_device_unusable(rc);
    return rc;
}

int DeviceRunnerBase::acquire_transfer_storage_locked(
    uint32_t pipeline_slot, size_t bytes, size_t alignment, void **host_out, bool *out_of_memory
) {
    auto &slot = host_transfer_staging_[pipeline_slot];
    auto free_pinned_host = [this](void *ptr) -> int {
        if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
        return static_cast<int>(rtFreeHost(ptr));
    };
    bool cleanup_failed = false;
    const int rc = PreparedRunResources::acquire_pinned_image(
        slot.storage, retired_pinned_host_storage_, bytes, alignment,
        [](void **ptr, size_t raw_bytes) {
            return static_cast<int>(rtMallocHost(ptr, raw_bytes, 0));
        },
        free_pinned_host, host_out, &cleanup_failed
    );
    if (out_of_memory) *out_of_memory = rc == ACL_ERROR_RT_MEMORY_ALLOCATION && !cleanup_failed;
    if (rc != 0) {
        if (requires_device_reset(rc)) note_device_unusable(rc);
        if (cleanup_failed) {
            LOG_ERROR(
                "host-transfer staging: slot %u failed to free pinned candidate after allocation failure (%d); "
                "retained for teardown retry",
                pipeline_slot, rc
            );
        }
        return rc;
    }
    if (!can_accept_run()) {
        if (host_out != nullptr) *host_out = nullptr;
        return PTO_RUNTIME_ERR_INVALID_STATE;
    }
    return 0;
}

namespace {
constexpr size_t kDevicePhaseBytes = device_phase_buffer_bytes(PLATFORM_MAX_AICPU_THREADS_JUST_FOR_LAUNCH);

// Device slices can be packed in a different order from TaskArgs (e.g. INOUT before OUT).
// Derive the mapping from the existing bindings, without retaining another per-run argument list.
struct ProgramOutputLayout {
    std::array<int, CHIP_MAX_TENSOR_ARGS> order;
    std::array<size_t, CHIP_MAX_TENSOR_ARGS> offset;
    int count{0};

    explicit ProgramOutputLayout(const Runtime &runtime) {
        const auto &transfers = runtime.host_transfers();
        const auto &bound = runtime.get_orch_args();
        for (int i = 0; i < transfers.args->tensor_count(); ++i) {
            if (transfers.outputs[i]) order[count++] = i;
        }
        std::sort(order.begin(), order.begin() + count, [&](int a, int b) {
            return bound.tensor(a).buffer.addr < bound.tensor(b).buffer.addr;
        });
        size_t next = 0;
        for (int idx = 0; idx < count; ++idx) {
            const int i = order[idx];
            offset[i] = next;
            next += RetainedTempBump::align_up(transfers.args->tensor(i).nbytes());
        }
    }
};
}  // namespace

int DeviceRunnerBase::reserve_program_outputs(PreparedExecution &prepared) {
    if (!prepared.runtime) return 0;
    constexpr std::string_view platform = SIMPLER_PLATFORM_NAME;
    const bool stage_timing =
        (platform == "a5" || platform == "a5sim") && prepared.kernel_args.args.device_wall_data_base != 0 &&
        !execution_mode_latch().is_kernel() && !prepared.caller_owns_submission && prepared.caller_stream == nullptr;
    const bool outputs = prepared.runtime->has_pending_outputs();
    if (!outputs && !stage_timing) return 0;
    const auto &transfers = prepared.runtime->host_transfers();
    const int count = outputs ? transfers.args->tensor_count() : 0;
    size_t bytes = 0;
    for (int i = 0; i < count; ++i) {
        if (!transfers.outputs[i]) continue;
        const size_t size = transfers.args->tensor(i).nbytes();
        const size_t aligned = RetainedTempBump::align_up(size);
        if (aligned < size || aligned > SIZE_MAX - bytes) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        bytes += aligned;
    }
    const size_t phase_offset = bytes;
    if (stage_timing) {
        if (bytes > SIZE_MAX - kDevicePhaseBytes) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        bytes += kDevicePhaseBytes;
    }
    const auto slot = prepared.pipeline_slot;
    std::lock_guard<std::mutex> storage_lock(prepared_storage_mutex_);
    if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
    if (slot >= host_transfer_staging_.size()) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    auto &storage = host_transfer_staging_[slot];
    if (!storage.checked_out || storage.checked_out->load(std::memory_order_acquire))
        return PTO_RUNTIME_ERR_INVALID_STATE;
    void *out = nullptr;
    bool out_of_memory = false;
    auto acquire = [&] {
        return acquire_transfer_storage_locked(slot, bytes, RetainedTempBump::kAlignment, &out, &out_of_memory);
    };
    int rc = acquire();
    if (out_of_memory) {
        bool reclaimed = false;
        const int free_rc = reclaim_idle_transfers_locked(reclaimed);
        if (free_rc != 0) return free_rc;
        if (reclaimed) rc = acquire();
        if (out_of_memory) {
            prepared.direct_output_copy = outputs;
            return 0;
        }
    }
    if (rc != 0) return rc;
    prepared.output_staging = std::shared_ptr<std::byte>(storage.storage, static_cast<std::byte *>(out));
    if (stage_timing) prepared.phase_staging = prepared.output_staging.get() + phase_offset;
    return 0;
}

int DeviceRunnerBase::queue_program_outputs(PreparedExecution &prepared, rtStream_t stream) {
    if (!prepared.output_staging) return 0;
    if (prepared.phase_staging) {
        // The device sets task_timing_tail_used during execution. One fenced DMA covers either outcome.
        const auto *source = reinterpret_cast<const void *>(prepared.kernel_args.args.device_wall_data_base);
        const int rc = aclrtMemcpyAsync(
            prepared.phase_staging, kDevicePhaseBytes, source, kDevicePhaseBytes, ACL_MEMCPY_DEVICE_TO_HOST, stream
        );
        if (rc != 0) return rc;
        if (!prepared.runtime->has_pending_outputs()) return 0;
    }
    const auto &bound = prepared.runtime->get_orch_args();
    const auto &args = *prepared.runtime->host_transfers().args;
    const ProgramOutputLayout layout(*prepared.runtime);
    for (int idx = 0; idx < layout.count;) {
        const int first = layout.order[idx++];
        const auto src = bound.tensor(first).buffer.addr;
        const auto offset = layout.offset[first];
        size_t bytes = args.tensor(first).nbytes();
        // Combine adjacent output slices including only their alignment padding.
        // A gap occupied by an input starts a new transfer.
        while (idx < layout.count) {
            const int next = layout.order[idx];
            const auto delta = layout.offset[next] - offset;
            if (bound.tensor(next).buffer.addr - src != delta) break;
            bytes = delta + args.tensor(next).nbytes();
            ++idx;
        }
        const int rc = aclrtMemcpyAsync(
            prepared.output_staging.get() + offset, bytes, bound.tensor(first).data_as<void>(), bytes,
            ACL_MEMCPY_DEVICE_TO_HOST, stream
        );
        if (rc != 0) return rc;
    }
    return 0;
}

void DeviceRunnerBase::finish_program_outputs(ActiveExecution &active, const HostApi &api) {
    auto &prepared = *active.prepared;
    auto staging = std::move(prepared.output_staging);
    prepared.phase_staging = nullptr;
    const bool direct = std::exchange(prepared.direct_output_copy, false);
    // A cancelled producer leaves old contents in a reused OUT slice. Its queued
    // DMA has stopped, but those bytes must never reach the new caller.
    if (active.progress != LaunchProgress::Complete ||
        (prepared.execution_gate && prepared.execution_gate->cancelled()))
        return;
    if (direct) {
        STRACE("chip.run.copy_direct_outputs");
        active.direct_output_rc = copy_back_host_outputs(*prepared.runtime, api);
        return;
    }
    if (!staging || !prepared.runtime->has_pending_outputs()) return;
    STRACE("chip.run.copy_staged_outputs");
    const auto &transfers = prepared.runtime->host_transfers();
    const ProgramOutputLayout layout(*prepared.runtime);
    for (int i = 0; i < transfers.args->tensor_count(); ++i) {
        if (!transfers.outputs[i]) continue;
        const auto &host = transfers.args->tensor(i);
        std::memcpy(host.data_as<void>(), staging.get() + layout.offset[i], host.nbytes());
    }
}

void DeviceRunnerBase::release_host_transfer_staging(uint32_t pipeline_slot) noexcept {
    if (pipeline_slot >= host_transfer_staging_.size()) return;
    if (host_transfer_staging_[pipeline_slot].checked_out) {
        host_transfer_staging_[pipeline_slot].checked_out->store(false, std::memory_order_release);
    }
}

int DeviceRunnerBase::reclaim_pinned_host_storage_locked(
    bool include_active_slots, simpler::DeviceReleaseOutcome *outcome_out
) {
    simpler::DeviceReleaseOutcome local;
    auto finish = [&]() {
        if (outcome_out != nullptr) (void)outcome_out->merge(local);
        return local.error_or_reset();
    };
    auto free_pinned = [](void *ptr) {
        return static_cast<int>(rtFreeHost(ptr));
    };
    if (include_active_slots) {
        auto release_slot_host = [&](std::shared_ptr<AlignedImageStorage> &host) -> bool {
            if (!host || !host->is_pinned() || host.use_count() != 1) return true;
            if (!can_accept_run()) return false;
            const int rc = host->release_pinned(free_pinned);
            if (rc == 0) {
                host.reset();
                return can_accept_run();
            }
            if (!local.record(rc)) {
                note_device_unusable(rc);
                return false;
            }
            return can_accept_run();
        };
        for (auto &bind : scheduler_state_storage_) {
            if (!release_slot_host(bind.execution.host)) return finish();
            if (!release_slot_host(bind.profiling.host)) return finish();
        }
        for (auto &staging : host_transfer_staging_) {
            if (staging.checked_out && staging.checked_out->load(std::memory_order_acquire)) {
                (void)local.record(PTO_RUNTIME_ERR_INVALID_STATE);
                continue;
            }
            if (!release_slot_host(staging.storage)) return finish();
        }
    }
    for (auto it = retired_pinned_host_storage_.begin(); it != retired_pinned_host_storage_.end();) {
        if (!can_accept_run()) return finish();
        if (it->use_count() > 1) {
            ++it;
            continue;
        }
        const int rc = (*it)->release_pinned(free_pinned);
        if (rc != 0) {
            ++it;
            if (!local.record(rc)) {
                note_device_unusable(rc);
                return finish();
            }
        } else {
            it = retired_pinned_host_storage_.erase(it);
        }
    }
    return finish();
}

int DeviceRunnerBase::release_scheduler_state_storage(simpler::DeviceReleaseOutcome *outcome_out) {
    simpler::DeviceReleaseOutcome outcome;
    auto finish = [&]() {
        if (outcome_out != nullptr) (void)outcome_out->merge(outcome);
        return outcome.error_or_reset();
    };
    {
        std::lock_guard<std::mutex> storage_lock(prepared_storage_mutex_);
        for (auto &bind : scheduler_state_storage_) {
            bind.execution.device.reset();
            bind.profiling.device.reset();
            if (bind.execution.host && !bind.execution.host->is_pinned()) bind.execution.host.reset();
            if (bind.profiling.host && !bind.profiling.host->is_pinned()) bind.profiling.host.reset();
        }
        for (auto &staging : host_transfer_staging_) {
            if (staging.checked_out && staging.checked_out->load(std::memory_order_acquire)) continue;
            if (staging.storage && !staging.storage->is_pinned()) staging.storage.reset();
        }
        (void)reclaim_pinned_host_storage_locked(/*include_active_slots=*/true, &outcome);
    }
    if (outcome.has_reset() || !can_accept_run()) return finish();
    if (shared_scheduler_state_) {
        if (shared_scheduler_state_.use_count() != 1) {
            (void)outcome.record(PTO_RUNTIME_ERR_INVALID_STATE);
            return finish();
        }
        auto stopped = [](void *ctx) -> bool {
            return !static_cast<DeviceRunnerBase *>(ctx)->can_accept_run();
        };
        int sched_first = 0;
        const int rc = shared_scheduler_state_->release(
            [this](void *ptr) {
                return mem_alloc_.free(ptr);
            },
            [](int err) noexcept {
                return requires_device_reset(err);
            },
            &sched_first, stopped, this, PTO_RUNTIME_ERR_INVALID_STATE
        );
        if (sched_first != 0) (void)outcome.record(sched_first);
        if (!outcome.record(rc)) note_device_unusable(rc);
    }
    return finish();
}

void DeviceRunnerBase::abandon_scheduler_state_storage() {
    std::lock_guard<std::mutex> storage_lock(prepared_storage_mutex_);
    if (shared_scheduler_state_) shared_scheduler_state_->abandon();
    for (auto &entry : retired_prepared_schedulers_)
        entry->abandon();
    retired_prepared_schedulers_.clear();
    for (auto &bind : scheduler_state_storage_) {
        bind.execution.device.reset();
        bind.profiling.device.reset();
        if (bind.execution.host) bind.execution.host->abandon_pinned();
        if (bind.profiling.host) bind.profiling.host->abandon_pinned();
        bind.execution.host.reset();
        bind.profiling.host.reset();
    }
    for (auto &staging : host_transfer_staging_) {
        if (staging.storage) staging.storage->abandon_pinned();
        staging.storage.reset();
        if (staging.checked_out) staging.checked_out->store(false, std::memory_order_release);
    }
    for (auto &entry : retired_pinned_host_storage_)
        entry->abandon_pinned();
    retired_pinned_host_storage_.clear();
}

int DeviceRunnerBase::acquire_sm_mirror(uint32_t pipeline_slot, size_t bytes, size_t alignment, void **addr_out) {
    if (addr_out == nullptr) return -1;
    *addr_out = nullptr;
    if (pipeline_slot >= sm_mirrors_.size()) return -1;
    return sm_mirrors_[pipeline_slot].acquire(bytes, alignment, addr_out) == 0 ? 0 : -1;
}

int DeviceRunnerBase::acquire_run_image_staging(
    uint32_t pipeline_slot, size_t bytes, size_t alignment, void **addr_out, size_t image_reference_count
) {
    if (addr_out == nullptr) return -1;
    *addr_out = nullptr;
    if (pipeline_slot >= run_image_stagings_.size() || alignment == 0 || (alignment & (alignment - 1)) != 0) return -1;
    if (bytes != 0 && pipeline_slot < submission_storage_.size()) {
        const size_t graph_bytes = submission_storage_[pipeline_slot]->args.graph_section_bytes;
        RuntimeImagePacketLayout layout{};
        if (RuntimeImagePacketLayout::make(
                RUNTIME_LAUNCH_DESCRIPTOR_BYTES, graph_bytes, bytes, image_reference_count, layout
            )) {
            const size_t packet_align = std::max<size_t>(HBG_IMAGE_ALIGNMENT, alignment);
            const size_t data_pad = (alignment - (layout.data_offset % alignment)) % alignment;
            if (data_pad <= SIZE_MAX - layout.packet_bytes) {
                void *base = nullptr;
                if (PreparedRunResources::acquire_image(
                        run_image_stagings_[pipeline_slot], layout.packet_bytes + data_pad, packet_align, &base
                    ) != 0)
                    return -1;
                auto &owner = *run_image_stagings_[pipeline_slot];
                owner.packet_base = static_cast<std::byte *>(base) + data_pad;
                owner.packet_layout = layout;
                owner.image_bytes = bytes;
                *addr_out = owner.packet_base + layout.data_offset;
                return 0;
            }
        }
    }
    return PreparedRunResources::acquire_image(run_image_stagings_[pipeline_slot], bytes, alignment, addr_out) == 0 ?
               0 :
               -1;
}

void DeviceRunnerBase::release_run_image_stagings() {
    for (auto &staging : run_image_stagings_)
        staging.reset();
}

void DeviceRunnerBase::release_sm_mirrors() {
    for (size_t slot = 0; slot < prepare_plans_.size(); ++slot) {
        prepare_plans_[slot].reset();
        // Teardown destroys the saved host plan, including its growth owner.
        // Workspace references and quarantine still require their own proofs.
        auto_admission_.end_plan(static_cast<uint32_t>(slot));
    }
    for (auto &scratch : orchestration_scratch_)
        scratch.reset();
    for (RetainedSmMirror &mirror : sm_mirrors_) {
        mirror.storage.reset();
        mirror.capacity = 0;
    }
}

void DeviceRunnerBase::release_graph_staging() {
    for (RetainedGraphStaging &staging : graph_staging_) {
        staging.bytes.clear();
        staging.bytes.shrink_to_fit();
    }
}

int DeviceRunnerBase::clear_temporary_buffer(simpler::DeviceReleaseOutcome *outcome_out) {
    simpler::DeviceReleaseOutcome outcome;
    bool cut_off = false;
    auto finish = [&]() {
        if (outcome_out != nullptr) (void)outcome_out->merge(outcome);
        const int rc = outcome.error_or_reset();
        return (cut_off && rc == 0) ? PTO_RUNTIME_ERR_INVALID_STATE : rc;
    };
    for (auto &storage : temporary_storage_) {
        if (!can_accept_run()) {
            if (storage->base != nullptr) {
                cut_off = true;
                return finish();
            }
            continue;
        }
        if (storage->run_leases.load(std::memory_order_relaxed) != 0) {
            (void)outcome.record(PTO_RUNTIME_ERR_INVALID_STATE);
            return finish();
        }
        const int rc = storage->release(workspace_, [this](void *ptr) -> int {
            if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
            const int unmap_rc = drop_child_memory_host_view(ptr);
            if (unmap_rc != 0) return unmap_rc;
            if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
            return mem_alloc_.free(ptr);
        });
        if (!outcome.record(rc)) {
            note_device_unusable(rc);
            return finish();
        }
    }
    return finish();
}

void *DeviceRunnerBase::acquire_pooled_gm_heap(uint32_t pipeline_slot, uint32_t arena_bank) {
    {
        std::lock_guard<std::mutex> lock(heap_lease_mutex_);
        if (pipeline_slot < heap_leases_.size() && heap_leases_[pipeline_slot].valid())
            return heap_leases_[pipeline_slot].base;
    }
    if (arena_bank >= arena_banks_.size()) return nullptr;
    DeviceArena &arena = this->arena_bank(arena_bank).gm_heap->arena;
    if (!arena.is_committed()) return nullptr;
    return arena.base();
}

ScratchPool::Lease DeviceRunnerBase::take_heap_lease(uint32_t pipeline_slot) {
    std::lock_guard<std::mutex> lock(heap_lease_mutex_);
    if (pipeline_slot >= heap_leases_.size()) return {};
    return std::exchange(heap_leases_[pipeline_slot], ScratchPool::Lease{});
}

void DeviceRunnerBase::release_heap_lease(uint32_t pipeline_slot) {
    const auto lease = take_heap_lease(pipeline_slot);
    if (lease.valid() && heap_pool_) heap_pool_->release(lease);
}

void DeviceRunnerBase::on_heap_released(void *raw) {
    if (workspace_.enabled() && raw != nullptr) workspace_.note_unpublished(raw);
}

void *DeviceRunnerBase::acquire_pooled_gm_sm(uint32_t arena_bank) {
    if (arena_bank >= arena_banks_.size()) return nullptr;
    DeviceArena &arena = this->arena_bank(arena_bank).gm_sm->arena;
    if (!arena.is_committed()) return nullptr;
    return arena.base();
}

void *DeviceRunnerBase::acquire_pooled_runtime_arena(uint32_t arena_bank) {
    if (arena_bank >= arena_banks_.size()) return nullptr;
    DeviceArena &arena = this->arena_bank(arena_bank).runtime_pool->arena;
    if (!arena.is_committed()) return nullptr;
    return arena.base();
}

int DeviceRunnerBase::initialize_runtime_arena(uint32_t bank, const void *args, size_t size) {
    if (bank >= arena_banks_.size() || !args || !size) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    auto &region = *arena_bank(bank).runtime_pool;
    if (!region.arena.is_committed()) return PTO_RUNTIME_ERR_INVALID_STATE;
    // A retained recording can take over idle storage. Reuse never writes
    // through an address that an earlier invocation may still be using.
    if (!region.instance_owner) {
        // Use the worker control stream even if a caller stream is recording.
        const auto stream = execution_mode_latch().is_kernel() ?
                                kernel_exec_state_.hidden_stream(KernelStreamKind::Aicpu) :
                                stream_aicpu_;
        const int rc =
            launch_aicpu_payload(stream, const_cast<void *>(args), size, host::KernelNames::InitInstanceName, 1);
        if (rc != 0) return rc;
        const int sync_rc = aclrtSynchronizeStreamWithTimeout(stream, timeout_config_.stream_sync_timeout_ms);
        if (sync_rc != 0) {
            note_device_unusable(sync_rc);
            return sync_rc;
        }
    }
    region.instance_owner = workspace_prepare_state().owner;
    return 0;
}

int DeviceRunnerBase::setup_static_arena(
    uint32_t pipeline_slot, RegionBanks banks, bool pooled_heap, size_t gm_heap_size, size_t gm_sm_size,
    size_t runtime_arena_size, bool shared_runtime_arena, size_t gm_heap_alloc_size
) {
    if (pipeline_slot >= arena_banks_.size()) {
        LOG_ERROR("pipeline slot %u is outside [0, %zu)", pipeline_slot, arena_banks_.size());
        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    }
    for (uint32_t bank : {banks.heap, banks.sm, banks.image}) {
        if (bank >= arena_banks_.size()) {
            LOG_ERROR("arena bank %u is outside [0, %zu)", bank, arena_banks_.size());
            return PTO_RUNTIME_ERR_INTERNAL;
        }
    }
    constexpr size_t kAlignPad = DeviceArena::kDefaultBaseAlign - 1;
    if (pooled_heap && (gm_heap_size == 0 || gm_heap_size > SIZE_MAX - kAlignPad)) {
        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    }
    if (!can_accept_run()) return PTO_RUNTIME_ERR_INTERNAL;
    // Context-owned allocations can arrive without a prepare transaction. The
    // region setters only target an active scope, so establish a context-epoch
    // scope here; otherwise every arena publishes under the default region and
    // a later request can reuse the same backing.
    std::optional<PrepareWorkspaceScope> context_workspace;
    if (active_workspace_plan() == nullptr) {
        try {
            context_workspace.emplace(pipeline_slot);
        } catch (...) {
            LOG_ERROR("setup_static_arena: context workspace plan initialization failed");
            return PTO_RUNTIME_ERR_INTERNAL;
        }
    }
    const uint32_t admission_slot = workspace_prepare_state().pipeline_slot;
    if (!pooled_heap) {
        release_heap_lease(pipeline_slot);
    } else {
        // Pre-size the slot lease table before staging any heap or peer region so
        // post-publication commit cannot fail with `std::bad_alloc` after peer
        // regions have already published.
        try {
            std::lock_guard<std::mutex> lock(heap_lease_mutex_);
            const size_t required_slots = static_cast<size_t>(pipeline_slot) + 1;
            if (required_slots > heap_leases_.size()) heap_leases_.resize(required_slots);
        } catch (...) {
            LOG_ERROR("setup_static_arena: failed to reserve heap lease slot %u", pipeline_slot);
            return PTO_RUNTIME_ERR_INTERNAL;
        }
    }
    // Reclaim drained prepared regions and retired heap generations before
    // staging any new pooled heap or bank regions so freed quota and physical
    // device memory are visible to the first allocation attempt without
    // disturbing unrelated detached peer regions.
    const int reclaim_rc = reclaim_prepared_storage();
    if (reclaim_rc != 0) {
        if (requires_device_reset(reclaim_rc)) note_device_unusable(reclaim_rc);
        return reclaim_rc;
    }
    if (!can_accept_run()) return PTO_RUNTIME_ERR_INTERNAL;
    if (pooled_heap && workspace_.enabled() &&
        workspace_.has_reclaimable_arena_region(WorkspaceManager::ArenaRegion::GmHeap)) {
        const int heap_reclaim_rc = workspace_.reclaim_obsolete_arena_region(WorkspaceManager::ArenaRegion::GmHeap);
        if (heap_reclaim_rc != 0) {
            if (requires_device_reset(heap_reclaim_rc)) note_device_unusable(heap_reclaim_rc);
            return heap_reclaim_rc;
        }
    }

    auto saturating_add = [](size_t a, size_t b) noexcept {
        return a > SIZE_MAX - b ? SIZE_MAX : a + b;
    };
    const size_t required_gm_heap_size = gm_heap_size;
    size_t peer_need = 0;
    const WorkspaceManager::RegionKey heap_region =
        WorkspaceManager::arena_region(banks.heap, WorkspaceManager::ArenaRegion::GmHeap);
    // Scoped transaction owning a pooled-heap lease, candidate-generation
    // rollback/commit, explicit release status, and scoped obsolete-block
    // reclamation across every early return, retry, or exception unwind in
    // `setup_static_arena`.
    struct PooledHeapTransaction {
        DeviceRunnerBase &runner;
        uint32_t slot;
        RegionBanks banks;
        WorkspaceManager::RegionKey heap_region;
        bool pooled;
        ScratchPool::Lease lease{};
        bool lease_held{false};
        bool growth_pending{false};
        bool provisional_lease{false};
        bool ref_registered{false};
        bool heap_reclaim_needed{false};
        uint32_t aborted_peer_region_mask{0};
        simpler::DeviceReleaseOutcome tx_release_outcome{};
        bool settled{false};

        PooledHeapTransaction(
            DeviceRunnerBase &r, uint32_t s, RegionBanks b, WorkspaceManager::RegionKey hr, bool p
        ) noexcept :
            runner(r),
            slot(s),
            banks(b),
            heap_region(hr),
            pooled(p) {}
        ~PooledHeapTransaction() {
            if (!settled) (void)rollback_and_settle();
        }
        PooledHeapTransaction(const PooledHeapTransaction &) = delete;
        PooledHeapTransaction &operator=(const PooledHeapTransaction &) = delete;

        void note_acquired(const ScratchPool::Lease &acquired, bool grew, bool registered) noexcept {
            lease = acquired;
            lease_held = true;
            growth_pending = grew;
            provisional_lease = acquired.provisional;
            ref_registered = registered;
        }
        void note_ref_registered() noexcept { ref_registered = true; }
        void note_heap_reclaim_needed() noexcept { heap_reclaim_needed = true; }
        void note_aborted_peer_region(size_t region_idx) noexcept { aborted_peer_region_mask |= (1u << region_idx); }
        void note_release_outcome(const simpler::DeviceReleaseOutcome &outcome) noexcept {
            (void)tx_release_outcome.merge(outcome);
        }
        void note_release_rc(int rc) noexcept { (void)tx_release_outcome.record(rc); }
        void dismiss() noexcept { settled = true; }

        int reclaim_scoped_regions(bool reclaim_heap, uint32_t peer_region_mask) {
            if (!runner.workspace_.enabled() || !runner.can_accept_run()) return 0;
            int error = 0;
            auto capture_rc = [&](int rc) {
                error = select_workspace_platform_rc(error, rc);
                if (requires_device_reset(rc)) runner.note_device_unusable(rc);
            };
            if (reclaim_heap && runner.workspace_.has_reclaimable_arena_region(WorkspaceManager::ArenaRegion::GmHeap)) {
                const int rc = runner.workspace_.reclaim_obsolete_arena_region(WorkspaceManager::ArenaRegion::GmHeap);
                capture_rc(rc);
                if (requires_device_reset(rc)) return error;
            }
            for (uint32_t region_idx = 1; region_idx < 3; ++region_idx) {
                if ((peer_region_mask & (1u << region_idx)) == 0) continue;
                const WorkspaceManager::RegionKey peer_region = WorkspaceManager::arena_region(
                    bank_for_region(banks, region_idx), static_cast<WorkspaceManager::ArenaRegion>(region_idx)
                );
                if (runner.workspace_.has_reclaimable_region(peer_region)) {
                    const int rc = runner.workspace_.reclaim_obsolete_region(peer_region);
                    capture_rc(rc);
                    if (requires_device_reset(rc)) return error;
                }
            }
            return error;
        }

        int rollback_or_release(bool *rolled_back_out = nullptr) {
            if (rolled_back_out != nullptr) *rolled_back_out = false;
            const int last_rc = select_workspace_platform_rc(
                workspace_prepare_state().last_platform_rc, tx_release_outcome.error_or_reset()
            );
            const bool poison_abandon = !runner.can_accept_run() || requires_device_reset(last_rc);
            if (requires_device_reset(last_rc)) runner.note_device_unusable(last_rc);
            const bool reclaim_heap = heap_reclaim_needed || growth_pending || provisional_lease;
            heap_reclaim_needed = false;
            const uint32_t peer_mask = aborted_peer_region_mask;
            aborted_peer_region_mask = 0;
            simpler::DeviceReleaseOutcome release_outcome;
            if (lease_held && runner.heap_pool_) {
                lease_held = false;
                if (runner.workspace_.enabled() && ref_registered && workspace_prepare_state().run) {
                    (void)runner.workspace_.release_ref(lease.raw, workspace_prepare_state().run, /*unpublish=*/false);
                    ref_registered = false;
                }
                if (growth_pending || provisional_lease) {
                    growth_pending = false;
                    provisional_lease = false;
                    const bool rolled_back = runner.heap_pool_->rollback_unused_growth(
                        lease,
                        [&](void *restored_raw) {
                            if (runner.workspace_.enabled())
                                runner.workspace_.note_published(heap_region, restored_raw);
                        },
                        /*abandon_device_storage=*/poison_abandon, &release_outcome
                    );
                    if (rolled_back_out != nullptr) *rolled_back_out = rolled_back;
                } else {
                    runner.heap_pool_->release(lease);
                }
            }
            note_release_outcome(release_outcome);
            const int unmanaged_release_rc = release_outcome.error_or_reset();
            if (requires_device_reset(unmanaged_release_rc)) runner.note_device_unusable(unmanaged_release_rc);
            if (poison_abandon || !runner.can_accept_run()) return unmanaged_release_rc;
            const int scoped_rc = reclaim_scoped_regions(reclaim_heap, peer_mask);
            note_release_rc(scoped_rc);
            return select_workspace_platform_rc(unmanaged_release_rc, scoped_rc);
        }

        int rollback_and_settle() {
            if (pooled && runner.auto_admission_.enabled()) runner.rollback_workspace_claims();
            const int rc = rollback_or_release();
            settled = true;
            return rc;
        }

        // Single unified commit point for pooled heap growth: mark the
        // generation committed, unpin and reclaim any superseded predecessor
        // only after both heap and peer regions have succeeded and been
        // registered.
        int commit(ArenaBank &image_bank) {
            if (!runner.can_accept_run()) return PTO_RUNTIME_ERR_INTERNAL;
            const bool commit_heap_growth = growth_pending || provisional_lease;
            const ScratchPool::Lease previous = runner.take_heap_lease(slot);
            if (previous.valid()) runner.heap_pool_->release(previous);
            simpler::DeviceReleaseOutcome release_outcome;
            auto stopped = [](void *ctx) -> bool {
                return !static_cast<DeviceRunnerBase *>(ctx)->can_accept_run();
            };
            if (commit_heap_growth) {
                growth_pending = false;
                provisional_lease = false;
                (void)runner.heap_pool_->commit_growth(lease, &release_outcome, stopped, &runner);
            } else if (previous.valid() && runner.can_accept_run()) {
                (void)runner.heap_pool_->reclaim_retired(&release_outcome, stopped, &runner);
            }
            note_release_outcome(release_outcome);
            const int unmanaged_release_rc = release_outcome.error_or_reset();
            const uint32_t peer_mask = aborted_peer_region_mask;
            aborted_peer_region_mask = 0;
            heap_reclaim_needed = false;
            if (requires_device_reset(unmanaged_release_rc)) {
                runner.note_device_unusable(unmanaged_release_rc);
                return unmanaged_release_rc;
            }
            const int scoped_rc = reclaim_scoped_regions(/*reclaim_heap=*/true, peer_mask);
            note_release_rc(scoped_rc);
            const int heap_reclaim_rc = select_workspace_platform_rc(unmanaged_release_rc, scoped_rc);
            if (heap_reclaim_rc != 0) {
                if (requires_device_reset(heap_reclaim_rc)) runner.note_device_unusable(heap_reclaim_rc);
                return heap_reclaim_rc;
            }
            if (!runner.can_accept_run()) return PTO_RUNTIME_ERR_INTERNAL;
            {
                std::lock_guard<std::mutex> lock(runner.heap_lease_mutex_);
                runner.heap_leases_[slot] = lease;
                lease_held = false;
            }
            image_bank.runtime_pool->instance_heap_generation = lease.generation_id;
            settled = true;
            return 0;
        }
    };
    PooledHeapTransaction heap_tx(*this, pipeline_slot, banks, heap_region, pooled_heap);
    // Stage pooled heap growth strictly copy-on-write (matching gm_sm and
    // runtime_pool): never retire or free the committed predecessor before the
    // new heap and every peer region succeed, so quota or physical allocation
    // failure always preserves the previous heap's address and capacity.
    auto acquire_pooled_heap = [&](size_t target_size) -> GrowthAttempt {
        ScratchPool::Lease acquired_lease;
        bool heap_grew = false;
        int acquire_unmanaged_release_rc = 0;
        auto record_heap_reclaim_failure = [&](int reclaim_rc) -> GrowthAttempt {
            heap_tx.note_release_rc(reclaim_rc);
            if (requires_device_reset(reclaim_rc)) note_device_unusable(reclaim_rc);
            if (auto *plan = active_workspace_plan()) {
                plan->last_refusal = WorkspaceManager::AcquireRefusal::Degraded;
                plan->last_platform_rc = select_workspace_platform_rc(plan->last_platform_rc, reclaim_rc);
            }
            return GrowthAttempt::Degraded;
        };
        auto reclaim_obsolete_gm_heap = [&]() -> int {
            if (!workspace_.enabled() || !can_accept_run() ||
                !workspace_.has_reclaimable_arena_region(WorkspaceManager::ArenaRegion::GmHeap)) {
                return 0;
            }
            return workspace_.reclaim_obsolete_arena_region(WorkspaceManager::ArenaRegion::GmHeap);
        };
        int retry_reclaim_rc = 0;
        const auto heap_growth = grow_with_one_retry(
            admission_slot, /*rollback_before_retry=*/true,
            [&] {
                set_workspace_plan_region(heap_region);
                set_workspace_plan_region_backing(heap_pool_->current_raw());
                clear_workspace_plan_refusal();
                ScratchPool::Lease lease;
                bool attempt_grew = false;
                void *failed_candidate_raw = nullptr;
                auto on_new_gen = [&](void *raw, std::shared_ptr<const void> *backing_out) -> int {
                    clear_workspace_plan_refusal();
                    if (!workspace_.enabled()) return 0;
                    // Record the candidate for post-`acquire` cleanup instead of
                    // dropping its ref or unpublishing here: `ScratchPool::acquire`'s
                    // abort path must finish `next->arena.release()` while the
                    // ledger still pins `raw` non-reclaimable.
                    failed_candidate_raw = raw;
                    if (!workspace_.reference(raw, workspace_prepare_state().run)) {
                        LOG_ERROR("setup_static_arena: pooled heap %p could not register this run as a consumer", raw);
                        return PTO_RUNTIME_ERR_INTERNAL;
                    }
                    auto backing = workspace_.retain_backing(raw);
                    if (!backing) return PTO_RUNTIME_ERR_INTERNAL;
                    workspace_.note_published(heap_region, raw);
                    commit_workspace_claims();
                    *backing_out = std::move(backing);
                    failed_candidate_raw = nullptr;
                    return 0;
                };
                auto allow_exact_fallback = [&]() -> bool {
                    if (!can_accept_run() || workspace_.degraded()) return false;
                    if (acquire_unmanaged_release_rc != 0 || heap_tx.tx_release_outcome.error_or_reset() != 0)
                        return false;
                    const auto &state = workspace_prepare_state();
                    return classify_growth_refusal(state.last_refusal, state.last_platform_rc) ==
                           GrowthAttempt::Refused;
                };
                auto try_acquire_once = [&]() -> int {
                    clear_workspace_plan_refusal();
                    failed_candidate_raw = nullptr;
                    auto release_failed_candidate = RAIIScopeGuard([&]() {
                        if (failed_candidate_raw == nullptr || !workspace_.enabled()) return;
                        void *const aborted_raw = std::exchange(failed_candidate_raw, nullptr);
                        heap_tx.note_heap_reclaim_needed();
                        if (!workspace_prepare_state().run) {
                            // `ScratchPool::acquire`'s abort guard already invoked
                            // `retire_`, unpublishing `aborted_raw`, and there is no
                            // run ref to drop; clear any TLS claim without touching
                            // `aborted_raw` again so concurrent reclaim + address
                            // reuse cannot unpublish a new live block.
                            if (auto_admission_.enabled()) commit_workspace_claims();
                            return;
                        }
                        if (auto_admission_.enabled()) rollback_workspace_claims();
                        else
                            (void)workspace_.release_ref(
                                aborted_raw, workspace_prepare_state().run, /*unpublish=*/true
                            );
                    });
                    simpler::DeviceReleaseOutcome attempt_release;
                    const int rc = heap_pool_->acquire(
                        required_gm_heap_size, &lease, target_size, on_new_gen, &attempt_grew,
                        /*defer_reclaim=*/true, allow_exact_fallback, &attempt_release
                    );
                    heap_tx.note_release_outcome(attempt_release);
                    acquire_unmanaged_release_rc =
                        select_workspace_platform_rc(acquire_unmanaged_release_rc, attempt_release.error_or_reset());
                    if (rc == 0) release_failed_candidate.dismiss();
                    return rc;
                };
                auto stopped = +[](void *ctx) -> bool {
                    return !static_cast<const DeviceRunnerBase *>(ctx)->can_accept_run();
                };
                simpler::DeviceReleaseOutcome retired_release;
                if (can_accept_run()) (void)heap_pool_->reclaim_retired(&retired_release, stopped, this);
                heap_tx.note_release_outcome(retired_release);
                const int retired_release_rc = retired_release.error_or_reset();
                if (retired_release_rc != 0) return record_heap_reclaim_failure(retired_release_rc);
                if (!can_accept_run()) return GrowthAttempt::Failed;
                if (const int reclaim_rc = reclaim_obsolete_gm_heap(); reclaim_rc != 0) {
                    return record_heap_reclaim_failure(reclaim_rc);
                }
                if (try_acquire_once() == 0) {
                    acquired_lease = lease;
                    heap_grew = attempt_grew;
                    return GrowthAttempt::Served;
                }
                if (acquire_unmanaged_release_rc != 0) {
                    return record_heap_reclaim_failure(acquire_unmanaged_release_rc);
                }
                // If `ScratchPool::acquire` drained a retired generation immediately
                // before backend allocation hit a physical ceiling (or an external
                // BackingLease dropped concurrently), physically free obsolete
                // GmHeap blocks outside `heap_pool_->mutex_` and retry once.
                if (workspace_.enabled() && !workspace_.degraded() && can_accept_run() &&
                    workspace_prepare_state().last_refusal == WorkspaceManager::AcquireRefusal::BackendFailed &&
                    classify_growth_refusal(
                        workspace_prepare_state().last_refusal, workspace_prepare_state().last_platform_rc
                    ) == GrowthAttempt::Refused &&
                    workspace_.has_reclaimable_arena_region(WorkspaceManager::ArenaRegion::GmHeap)) {
                    if (const int reclaim_rc = reclaim_obsolete_gm_heap(); reclaim_rc != 0) {
                        return record_heap_reclaim_failure(reclaim_rc);
                    }
                    if (try_acquire_once() == 0) {
                        acquired_lease = lease;
                        heap_grew = attempt_grew;
                        return GrowthAttempt::Served;
                    }
                    if (acquire_unmanaged_release_rc != 0) {
                        return record_heap_reclaim_failure(acquire_unmanaged_release_rc);
                    }
                }
                if (workspace_.enabled() &&
                    workspace_.has_reclaimable_arena_region(WorkspaceManager::ArenaRegion::GmHeap)) {
                    heap_tx.note_heap_reclaim_needed();
                }
                if (workspace_.degraded()) return GrowthAttempt::Degraded;
                return classify_growth_refusal(
                    workspace_prepare_state().last_refusal, workspace_prepare_state().last_platform_rc
                );
            },
            &retry_reclaim_rc
        );
        if (retry_reclaim_rc != 0) {
            heap_tx.note_release_rc(retry_reclaim_rc);
            if (auto *plan = active_workspace_plan()) {
                plan->last_refusal = WorkspaceManager::AcquireRefusal::Degraded;
                plan->last_platform_rc = select_workspace_platform_rc(plan->last_platform_rc, retry_reclaim_rc);
            }
        }
        if (heap_growth != GrowthAttempt::Served) return heap_growth;
        heap_tx.note_acquired(acquired_lease, heap_grew, workspace_.enabled() && heap_grew);
        if (workspace_.enabled() && !heap_grew) {
            // Another thread may have grown the pool between
            // `try_acquire_existing` and `acquire`, bypassing `on_new_gen`.
            if (!workspace_.reference(acquired_lease.raw, workspace_prepare_state().run)) {
                LOG_ERROR(
                    "setup_static_arena: pooled heap %p could not register this run as a consumer", acquired_lease.raw
                );
                return GrowthAttempt::Failed;
            }
            heap_tx.note_ref_registered();
        }
        if (acquire_unmanaged_release_rc != 0) return record_heap_reclaim_failure(acquire_unmanaged_release_rc);
        // If `ScratchPool::acquire` drained a retired generation right before
        // succeeding, free obsolete GmHeap blocks now (outside `heap_pool_->mutex_`)
        // so peer staging sees the freed physical memory.
        if (const int reclaim_rc = reclaim_obsolete_gm_heap(); reclaim_rc != 0) {
            return record_heap_reclaim_failure(reclaim_rc);
        }
        return GrowthAttempt::Served;
    };
    auto finish_heap_growth_refusal = [&](GrowthAttempt heap_growth) -> int {
        const int cleanup_reclaim_rc = heap_tx.rollback_and_settle();
        const int tx_release_rc =
            select_workspace_platform_rc(heap_tx.tx_release_outcome.error_or_reset(), cleanup_reclaim_rc);
        const GrowthAttempt refusal_outcome =
            (tx_release_rc != 0 || workspace_.degraded()) ? GrowthAttempt::Degraded : heap_growth;
        return resolve_workspace_refusal(
            admission_slot, AutoAdmissionState::Phase::Committing, required_gm_heap_size, refusal_outcome,
            workspace_prepare_state().last_refusal, workspace_prepare_state().last_platform_rc,
            PTO_RUNTIME_ERR_INTERNAL, tx_release_rc
        );
    };
    auto is_ordered_worker_instance = [&](size_t bank_heap_size, bool heap_changed) {
        if (heap_changed) return false;
        const auto &instance = arena_bank(banks.image).runtime_pool;
        return workspace_prepare_state().owner == WorkspaceRun::RetirementOwner::Worker &&
               instance->instance_owner == WorkspaceRun::RetirementOwner::Worker &&
               runtime_arena_size == instance->cached_size &&
               bank_heap_size == arena_bank(banks.heap).gm_heap->cached_size &&
               gm_sm_size == arena_bank(banks.sm).gm_sm->cached_size;
    };
    if (pooled_heap) {
        // Atomic fast-path reuse: increment `live_leases` under the pool mutex
        // without entering the growth admission path when capacity already
        // covers. Join provisionally if `current_` is still an uncommitted
        // growth so predecessor protection holds until a consumer commits or
        // the final provisional consumer rolls back.
        ScratchPool::Lease existing_lease;
        if (heap_pool_->try_acquire_existing(required_gm_heap_size, &existing_lease, /*provisional=*/true)) {
            heap_tx.note_acquired(existing_lease, /*grew=*/false, /*registered=*/false);
            if (workspace_.enabled()) {
                // `on_new_gen` already published this generation under
                // `heap_pool_->mutex_`; re-publishing outside that mutex would
                // race with a concurrent growth and clobber the newer
                // generation's current flag.
                if (!workspace_.reference(existing_lease.raw, workspace_prepare_state().run)) {
                    LOG_ERROR(
                        "setup_static_arena: pooled heap %p could not register this run as a consumer",
                        existing_lease.raw
                    );
                    const int rb_rc = heap_tx.rollback_and_settle();
                    return requires_device_reset(rb_rc) ? rb_rc : PTO_RUNTIME_ERR_INTERNAL;
                }
                heap_tx.note_ref_registered();
            }
        } else {
            // Estimate peer region replacement bytes in this call so optional
            // quantized heap headroom does not starve gm_sm/runtime_pool.
            {
                std::lock_guard<std::mutex> storage_lock(prepared_storage_mutex_);
                const auto &sm_region = arena_bank(banks.sm).gm_sm;
                const auto &image_region = arena_bank(banks.image).runtime_pool;
                if (gm_sm_size != 0 && (!sm_region->arena.is_committed() || gm_sm_size > sm_region->cached_size ||
                                        sm_region.use_count() > 1)) {
                    peer_need = saturating_add(peer_need, saturating_add(gm_sm_size, kAlignPad));
                }
                if (runtime_arena_size != 0 &&
                    (!image_region->arena.is_committed() || runtime_arena_size > image_region->cached_size ||
                     (!shared_runtime_arena && image_region.use_count() > 1))) {
                    peer_need = saturating_add(peer_need, saturating_add(runtime_arena_size, kAlignPad));
                }
            }
            size_t heap_target_size =
                gm_heap_alloc_size > required_gm_heap_size ? gm_heap_alloc_size : required_gm_heap_size;
            if (workspace_.limit_enforced() && heap_target_size > required_gm_heap_size) {
                const size_t quantized_total = saturating_add(saturating_add(heap_target_size, kAlignPad), peer_need);
                // Keep optional quantization headroom only when it fits
                // alongside existing live/idle allocations without starving
                // peer regions.
                if (quantized_total == SIZE_MAX || !workspace_.budget_allows_with_reclaim(quantized_total)) {
                    heap_target_size = required_gm_heap_size;
                }
            }
            set_workspace_plan_region(heap_region);
            if (auto_admission_.enabled()) {
                const int permission = claim_growth_permission(admission_slot, AutoAdmissionState::Phase::Committing);
                if (permission != 0) return permission;
            }
            const auto growth = acquire_pooled_heap(heap_target_size);
            if (growth != GrowthAttempt::Served) return finish_heap_growth_refusal(growth);
        }
        gm_heap_size = 0;
    }
    // Three independent device_malloc'd buffers: GM heap, shared memory,
    // runtime arena. Split out from a single large allocation because
    // the combined size can exceed the device allocator's largest contiguous
    // block. Each arena commits exactly one region, so its base() is the
    // pooled pointer the caller wants.
    //
    // A request an existing region already covers costs nothing: the region is
    // kept, so a repeated workload allocates nothing here. A region that must
    // grow is replaced through the staged transaction below, which is what
    // makes an allocation failure leave every region's address and capacity as
    // this call found them — at the price of holding old and new backing
    // together until publication.
    // Replacement is per region. Other regions in the same bank keep their
    // current addresses, even when a prepared run retains one of them.
    std::vector<std::pair<std::shared_ptr<ArenaRegion> *, std::shared_ptr<ArenaRegion>>> previous_regions;
    bool regions_committed = false;
    auto restore_regions = RAIIScopeGuard([&]() {
        if (regions_committed || previous_regions.empty()) return;
        std::lock_guard<std::mutex> storage_lock(prepared_storage_mutex_);
        for (auto &entry : previous_regions) {
            auto retired = std::find_if(
                retired_prepared_regions_.begin(), retired_prepared_regions_.end(), [&](const auto &retired) {
                    return retired.holds(entry.second);
                }
            );
            *entry.first = std::move(entry.second);
            if (retired != retired_prepared_regions_.end()) retired_prepared_regions_.erase(retired);
        }
    });
    bool pooled_heap_changed = false;
    int retain_failure_rc = 0;
    {
        std::lock_guard<std::mutex> storage_lock(prepared_storage_mutex_);
        pooled_heap_changed = pooled_heap && heap_tx.lease.generation_id !=
                                                 arena_bank(banks.image).runtime_pool->instance_heap_generation;
        // A worker orders complete uses of the fixed instance. Its predecessor
        // may still hold the regions, but binding a successor writes none of them.
        // Independent model recordings must retain their own three regions.
        const bool ordered_instance = is_ordered_worker_instance(gm_heap_size, pooled_heap_changed);
        for (size_t i = 0; i < 3; ++i) {
            auto &region = arena_bank(bank_for_region(banks, i)).region(i);
            if (ordered_instance || region.use_count() <= 1) continue;
            // Bind only builds the next launch's host image. A retained run
            // can reuse the same write target until a larger layout is needed.
            if (i == 2 && shared_runtime_arena && runtime_arena_size != 0 && runtime_arena_size <= region->cached_size)
                continue;
            if (previous_regions.empty()) {
                previous_regions.reserve(3);
                retired_prepared_regions_.reserve(retired_prepared_regions_.size() + 3);
            }
            auto next = std::make_shared<ArenaRegion>(&arena_alloc_trampoline, &arena_free_trampoline, this);
            PreparedRunResources::RetiredRegion retired;
            const int retain_rc = retired.retain(region, workspace_);
            if (retain_rc != 0) {
                retain_failure_rc = retain_rc;
                break;
            }
            retired_prepared_regions_.push_back(std::move(retired));
            previous_regions.emplace_back(&region, region);
            region = std::move(next);
        }
    }
    if (retain_failure_rc != 0) {
        const int rb_rc = heap_tx.rollback_and_settle();
        return requires_device_reset(rb_rc) ? rb_rc : retain_failure_rc;
    }
    ArenaBank &heap_bank = arena_bank(banks.heap);
    ArenaBank &sm_bank = arena_bank(banks.sm);
    ArenaBank &image_bank = arena_bank(banks.image);

    // The ledger keys a block by the one region that owns it, and the arena
    // allocation callback sees only a byte count, so each region names itself
    // just before its own backing is staged.
    struct PeerRegionContext : ArenaRegionAnnounce {
        void *aborted_staged[kMaxArenaTransactionRegions]{};
        size_t aborted_count{0};
        bool aborted_staged_region[kMaxArenaTransactionRegions]{};
        int last_announced_region{-1};
    };
    PeerRegionContext announce{{this, banks}};
    auto name_region = [](void *ctx, std::size_t region_index) {
        auto *a = static_cast<PeerRegionContext *>(ctx);
        a->last_announced_region = static_cast<int>(region_index);
        const uint32_t bank = bank_for_region(a->banks, region_index);
        a->runner->set_workspace_plan_region(
            WorkspaceManager::arena_region(bank, static_cast<WorkspaceManager::ArenaRegion>(region_index))
        );
        a->runner->set_workspace_plan_region_backing(a->runner->arena_region_backing(bank, region_index));
    };
    // The two boundaries at which a region stops publishing a block without a
    // successor taking over. Reported to the ledger, which owns the block the
    // arena is only using.
    auto region_gave_up = [](void *ctx, std::size_t region_index, ArenaRegionDisposition what, void *base) {
        auto *a = static_cast<PeerRegionContext *>(ctx);
        a->runner->note_arena_region_disposition(bank_for_region(a->banks, region_index), what, base);
        if (what == ArenaRegionDisposition::StageAborted && base != nullptr &&
            a->aborted_count < kMaxArenaTransactionRegions) {
            a->aborted_staged[a->aborted_count++] = base;
            if (region_index < kMaxArenaTransactionRegions) a->aborted_staged_region[region_index] = true;
        }
    };
    ArenaRegionRequest requests[] = {
        {&heap_bank.gm_heap->arena, &heap_bank.gm_heap->cached_size, gm_heap_size, "gm_heap", name_region, &announce,
         region_gave_up, &announce},
        {&sm_bank.gm_sm->arena, &sm_bank.gm_sm->cached_size, gm_sm_size, "gm_sm", name_region, &announce,
         region_gave_up, &announce},
        {&image_bank.runtime_pool->arena, &image_bank.runtime_pool->cached_size, runtime_arena_size, "runtime_pool",
         name_region, &announce, region_gave_up, &announce},
    };
    constexpr size_t kRegionCount = sizeof(requests) / sizeof(requests[0]);
    // What this call would have to replace, decided before anything is staged.
    // A bank every region already covers costs nothing and needs no growth
    // permission, which is what keeps a steady workload — and every reuse of an
    // already-proven slot — out of the grower's queue entirely.
    bool needs_growth = false;
    for (size_t i = 0; i < kRegionCount; ++i) {
        if (arena_region_action(requests[i]) == ArenaRegionAction::Replace) needs_growth = true;
    }
    if (needs_growth && auto_admission_.enabled()) {
        const int permission = claim_growth_permission(admission_slot, AutoAdmissionState::Phase::Committing);
        if (permission != 0) {
            const int rb_rc = heap_tx.rollback_and_settle();
            if (requires_device_reset(rb_rc)) return rb_rc;
            if (rb_rc != 0) return rb_rc;
            if (workspace_.enabled() && workspace_.degraded()) return PTO_RUNTIME_ERR_INTERNAL;
            return permission;
        }
    }
    BankArenaSetupOutcome outcome{};
    auto release_aborted_peer_refs = [&]() {
        if (pooled_heap && workspace_.enabled()) {
            for (size_t i = 1; i < kRegionCount; ++i) {
                if (announce.aborted_staged_region[i]) heap_tx.note_aborted_peer_region(i);
            }
            if (!workspace_prepare_state().run) {
                // `region_gave_up(StageAborted)` already unpublished every
                // aborted peer block and there is no run ref to drop; clear
                // TLS claims so rollback cannot call `release_ref(ptr, nullptr, true)`
                // after concurrent reclaim + address reuse.
                if (auto_admission_.enabled()) commit_workspace_claims();
            } else if (!auto_admission_.enabled()) {
                for (size_t j = 0; j < announce.aborted_count; ++j) {
                    (void)workspace_.release_ref(
                        announce.aborted_staged[j], workspace_prepare_state().run, /*unpublish=*/true
                    );
                }
                // A region that staged by reusing its own committed backing skips
                // StageAborted so the backing stays published; drop this failed
                // attempt's run reference without unpublishing so retries can reuse it.
                const int failed_region = outcome.transaction.failed_region >= 0 ? outcome.transaction.failed_region :
                                                                                   announce.last_announced_region;
                for (size_t i = 0; i < kRegionCount && static_cast<int>(i) < failed_region; ++i) {
                    if (arena_region_action(requests[i]) != ArenaRegionAction::Replace ||
                        announce.aborted_staged_region[i]) {
                        continue;
                    }
                    void *const same_backing = requests[i].arena->raw_backing();
                    if (same_backing != nullptr) {
                        (void)workspace_.release_ref(same_backing, workspace_prepare_state().run, /*unpublish=*/false);
                    }
                }
            }
        }
        announce.aborted_count = 0;
        announce.last_announced_region = -1;
        for (bool &flag : announce.aborted_staged_region)
            flag = false;
    };
    int peer_superseded_release_rc = 0;
    auto run_peer_setup = [&]() -> GrowthAttempt {
        peer_superseded_release_rc = 0;
        int retry_reclaim_rc = 0;
        const GrowthAttempt result = grow_with_one_retry(
            admission_slot, /*rollback_before_retry=*/true,
            [&] {
                announce.aborted_count = 0;
                announce.last_announced_region = -1;
                for (bool &flag : announce.aborted_staged_region)
                    flag = false;
                outcome = {};
                clear_workspace_plan_refusal();
                simpler::DeviceReleaseOutcome peer_release_outcome;
                // Capture explicit release faults even across throwing peer
                // allocs (independent of NRVO), and release aborted staged
                // peer blocks on every failed or throwing pooled-heap attempt
                // in FixedGrant mode so they are neither double-counted nor
                // leaked across retries, rollback, or unwind.
                auto cleanup_aborted_peers = RAIIScopeGuard([&]() {
                    heap_tx.note_release_outcome(peer_release_outcome);
                    if (peer_release_outcome.has_reset()) note_device_unusable(peer_release_outcome.reset_error);
                    release_aborted_peer_refs();
                });
                outcome =
                    run_bank_arena_setup(requests, kRegionCount, DeviceArena::kDefaultBaseAlign, &peer_release_outcome);
                heap_tx.note_release_outcome(peer_release_outcome);
                const int peer_unmanaged_release_rc = peer_release_outcome.error_or_reset();
                if (outcome.rc == 0) {
                    cleanup_aborted_peers.dismiss();
                    peer_superseded_release_rc = peer_unmanaged_release_rc;
                    return GrowthAttempt::Served;
                }
                if (peer_unmanaged_release_rc != 0) {
                    if (requires_device_reset(peer_unmanaged_release_rc)) {
                        note_device_unusable(peer_unmanaged_release_rc);
                    }
                    if (auto *plan = active_workspace_plan()) {
                        plan->last_refusal = WorkspaceManager::AcquireRefusal::Degraded;
                        plan->last_platform_rc =
                            select_workspace_platform_rc(plan->last_platform_rc, peer_unmanaged_release_rc);
                    }
                    return GrowthAttempt::Degraded;
                }
                if (workspace_.degraded()) return GrowthAttempt::Degraded;
                return classify_growth_refusal(
                    workspace_prepare_state().last_refusal, workspace_prepare_state().last_platform_rc
                );
            },
            &retry_reclaim_rc
        );
        if (retry_reclaim_rc != 0) {
            heap_tx.note_release_rc(retry_reclaim_rc);
            if (auto *plan = active_workspace_plan()) {
                plan->last_refusal = WorkspaceManager::AcquireRefusal::Degraded;
                plan->last_platform_rc = select_workspace_platform_rc(plan->last_platform_rc, retry_reclaim_rc);
            }
        }
        return result;
    };
    GrowthAttempt growth = run_peer_setup();
    int heap_unwind_reclaim_rc = 0;
    if (outcome.rc != 0 && pooled_heap && heap_tx.growth_pending && heap_tx.lease.capacity > required_gm_heap_size &&
        growth == GrowthAttempt::Refused && can_accept_run() && !workspace_.degraded()) {
        // Optional heap headroom may have succeeded while starving a peer
        // region (for example when workspace limits are unenforced and the
        // backend allocator runs out of memory). Roll back the unused growth
        // if no other consumer joined it, restore the predecessor, and retry
        // the combined request at exact `required_gm_heap_size`.
        const auto saved_last_refusal = workspace_prepare_state().last_refusal;
        const int saved_last_platform_rc = workspace_prepare_state().last_platform_rc;
        if (auto_admission_.enabled()) rollback_workspace_claims();
        bool rolled_back = false;
        heap_unwind_reclaim_rc = heap_tx.rollback_or_release(&rolled_back);
        if (heap_unwind_reclaim_rc != 0) {
            growth = GrowthAttempt::Degraded;
        } else if (rolled_back) {
            const GrowthAttempt exact_heap_growth = acquire_pooled_heap(required_gm_heap_size);
            if (exact_heap_growth != GrowthAttempt::Served) return finish_heap_growth_refusal(exact_heap_growth);
            growth = run_peer_setup();
        } else if (auto *plan = active_workspace_plan()) {
            plan->last_refusal = saved_last_refusal;
            plan->last_platform_rc = saved_last_platform_rc;
        }
    }
    regions_committed = outcome.rc == 0;
    // A new arena, SM or heap binding requires a fresh device construction.
    if (outcome.rc == 0 && (outcome.transaction.changed_regions != 0 || pooled_heap_changed)) {
        image_bank.runtime_pool->instance_owner.reset();
    }
    if (outcome.rc == 0 && peer_superseded_release_rc != 0) {
        // Peer regions are already published; commit their workspace claims
        // before rolling back any uncommitted provisional heap growth.
        if (workspace_.enabled()) commit_workspace_claims();
        if (requires_device_reset(peer_superseded_release_rc)) note_device_unusable(peer_superseded_release_rc);
        const int rb_rc = heap_tx.rollback_and_settle();
        return select_workspace_platform_rc(peer_superseded_release_rc, rb_rc);
    }
    if (outcome.rc == 0 && workspace_.enabled()) {
        // Publication transferred ownership to the regions. A later reference
        // failure must not roll those current blocks back into obsolete storage.
        commit_workspace_claims();
        // Every region this run now publishes is used by this plan, including
        // the ones whose existing capacity was enough and therefore allocated
        // nothing. A plan that read and wrote a region without registering as
        // its consumer would let a later growth treat those bytes as free.
        const int ref_rc = reference_bank_arenas(banks, requests, kRegionCount);
        if (ref_rc != 0) {
            const int rb_rc = heap_tx.rollback_and_settle();
            return requires_device_reset(rb_rc) ? rb_rc : ref_rc;
        }
    }
    if (outcome.rc == 0 && pooled_heap) {
        const int commit_rc = heap_tx.commit(image_bank);
        if (commit_rc != 0) return commit_rc;
    } else if (outcome.rc == 0) {
        image_bank.runtime_pool->instance_heap_generation = 0;
        heap_tx.dismiss();
    }
    if (outcome.rc != 0) {
        int rollback_reclaim_rc = heap_unwind_reclaim_rc;
        if (heap_unwind_reclaim_rc != 0) {
            heap_tx.dismiss();
        } else {
            rollback_reclaim_rc = heap_tx.rollback_and_settle();
        }
        const int failed = outcome.transaction.failed_region;
        const char *name = (failed >= 0 && static_cast<size_t>(failed) < kRegionCount) ? requests[failed].name : "?";
        const size_t requested =
            (failed >= 0 && static_cast<size_t>(failed) < kRegionCount) ? requests[failed].requested_size : 0;
        LOG_ERROR(
            "setup_static_arena: staging %s (%zu bytes) failed on banks heap=%u sm=%u image=%u; the selected banks "
            "keep their committed addresses and capacities",
            name, requested, banks.heap, banks.sm, banks.image
        );
        const int tx_release_rc =
            select_workspace_platform_rc(heap_tx.tx_release_outcome.error_or_reset(), rollback_reclaim_rc);
        const GrowthAttempt refusal_outcome =
            (tx_release_rc != 0 || workspace_.degraded()) ? GrowthAttempt::Degraded : growth;
        return resolve_workspace_refusal(
            admission_slot, AutoAdmissionState::Phase::Committing, requested, refusal_outcome,
            workspace_prepare_state().last_refusal, workspace_prepare_state().last_platform_rc, outcome.rc,
            tx_release_rc
        );
    }
    return outcome.rc;
}

std::thread DeviceRunnerBase::create_thread(std::function<void()> fn) {
    // A freshly spawned thread carries no CANN device context of its own, so
    // this bind creates one rather than taking anything from the caller — it
    // is the one rtSetDevice a borrowed-device context still owns, and it is
    // scoped to a thread this runner created.
    int dev_id = device_id_;
    return std::thread([dev_id, fn = std::move(fn)]() {
        rtSetDevice(dev_id);
        fn();
    });
}

int DeviceRunnerBase::bind_current_thread(int device_id) {
    if (device_id < 0) {
        LOG_ERROR("Invalid device_id: %d", device_id);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (device_id_ != -1 && device_id_ != device_id) {
        LOG_ERROR(
            "DeviceRunner already initialized on device %d; reset/finalize before switching to device %d", device_id_,
            device_id
        );
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    // CANN device context is per-thread, so every caller must attach explicitly.
    int rc = rtSetDevice(device_id);
    if (rc != 0) {
        LOG_ERROR("rtSetDevice(%d) failed: %d", device_id, rc);
        ACL_LOG_ERROR_DETAIL(rc);
        return rc;
    }
    return 0;
}

int DeviceRunnerBase::attach_current_thread(int device_id) {
    // Device binding and the op-execute watchdog belong to an owned program
    // context. enter_run_thread verifies the caller's device for a borrowed
    // context instead; finalize also skips this binding on a kernel latch.
    if (execution_mode_latch().is_kernel()) {
        LOG_ERROR("attach_current_thread: refused — a kernel-mode context does not own the caller's device");
        return PTO_RUNTIME_ERR_INVALID_STATE;
    }

    int rc = bind_current_thread(device_id);
    if (rc != 0) return rc;

    // Both writers of device_id_ — this one and adopt_borrowed_device — guard
    // on the still-unset value, and both run before any prepare, execution or
    // collector thread attaches. Prepared-run admission and execution
    // subsequently attach different host threads, so repeated same-value
    // writes here would still be a C++ data race.
    if (device_id_ == -1) {
        // A successful bind owns device state even if timeout configuration fails.
        device_id_ = device_id;
        device_unusable_observed_.store(!can_accept_run(), std::memory_order_release);
        timeout_configuration_rc_ = PTO_RUNTIME_ERR_INVALID_STATE;
        clear_initialization_error();
        timeout_config_ = resolve_onboard_timeout_config();
        // aclrtSetOpExecuteTimeOutV2 is device-global: it changes the
        // op-execute timeout of every operator any process runs on this
        // device, including the host framework's own. Only a context that
        // owns the device may set it.
        timeout_configuration_rc_ = configure_aicore_op_timeout();
    }
    return timeout_configuration_rc_;
}

int DeviceRunnerBase::adopt_borrowed_device(int device_id) {
    // The caller already holds this device current on its own threads, so the
    // only thing a kernel context takes from it is the identity: no
    // rtSetDevice, and no configure_aicore_op_timeout, which would rewrite the
    // op-execute watchdog for every other user of that card. Resolving the
    // timeout config is pure environment parsing and stays, because the stream
    // and scheduler timeouts derived from it are read on both identities.
    if (!execution_mode_latch().is_kernel()) {
        LOG_ERROR("adopt_borrowed_device: refused — the context has not latched kernel mode");
        return PTO_RUNTIME_ERR_INVALID_STATE;
    }
    if (device_id < 0) {
        LOG_ERROR("Invalid device_id: %d", device_id);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (device_id_ != -1 && device_id_ != device_id) {
        LOG_ERROR("DeviceRunner already on device %d; close before adopting device %d", device_id_, device_id);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (device_id_ == -1) {
        timeout_config_ = resolve_onboard_timeout_config();
        device_id_ = device_id;
    }
    return 0;
}

int DeviceRunnerBase::enter_run_thread() {
    if (!execution_mode_latch().is_kernel()) return attach_current_thread(device_id_);
    if (device_id_ < 0) return PTO_RUNTIME_ERR_INVALID_STATE;
    return validate_current_context();
}

int DeviceRunnerBase::validate_current_context() const {
    const int rc = kernel_exec_state_.validate_current_context();
    if (rc != 0) {
        LOG_ERROR("borrowed RTS context must be current on device %d: %d", device_id_, rc);
    }
    return rc;
}

void DeviceRunnerBase::stop_shared_collectors_for_device_failure() {
    dfx_execution_.stop();
    chip_swimlane_collector_.stop_for_device_failure();
    dump_collector_.stop_for_device_failure();
    pmu_collector_.stop_for_device_failure();
    scope_stats_collector_.stop_for_device_failure();
}

void DeviceRunnerBase::abandon_shared_collectors_after_device_reset() {
    calendar_samples_.abandon();
    chip_swimlane_collector_.abandon_after_device_reset();
    dump_collector_.abandon_after_device_reset();
    pmu_collector_.abandon_after_device_reset();
    scope_stats_collector_.abandon_after_device_reset();
}

void DeviceRunnerBase::abandon_native_run_owners_after_reset() {
    if (!terminal_reset_confirmed()) return;
    std::lock_guard<std::mutex> lock(native_run_mu_);
    native_run_observations_.clear();
    native_run_reservations_.fill(NativeRunReservation{});
    active_native_runs_.fill(NativeRunClaim{});
    active_native_run_count_ = 0;
}

static bool requires_device_reset(int rc) { return acl_error_requires_device_reset(rc); }

int DeviceRunnerBase::recover_failed_close(int rc) {
    // Retryable allocation/release errors preserve their owners. Device errors
    // require the same confirmed reset as execution failure, never a raw reset.
    // Managed A5 close can return an earlier ordinary release error (`rc`) while
    // latching a later fatal fault in `close_fatal_rc_`; trigger recovery on the
    // fatal fault while preserving `rc` as the caller-reported first error.
    const int fatal_rc = std::exchange(close_fatal_rc_, 0);
    const int reset_rc = requires_device_reset(rc) ? rc : (requires_device_reset(fatal_rc) ? fatal_rc : 0);
    if (reset_rc == 0 && can_accept_run()) return rc;
    if (execution_mode_latch_.latched_mode() != SIMPLER_MODE_PROGRAM) {
        if (can_accept_run() && reset_rc != 0) note_device_unusable(reset_rc);
        return rc;
    }
    if (can_accept_run() && reset_rc != 0) note_device_unusable(reset_rc);
    const bool managed_a5 = kA5CallerMemory && workspace_.enabled();
    const int recovery_rc = finalize_impl();
    if (managed_a5 && recovery_rc != 0) {
        LOG_ERROR("Managed close failed with %d, device recovery also failed with %d", rc, recovery_rc);
        return rc;
    }
    return recovery_rc != 0 ? recovery_rc : rc;
}

int DeviceRunnerBase::finalize() {
    if (!can_accept_run()) device_unusable_observed_.store(true, std::memory_order_release);
    if (external_buffer_borrows_live()) return PTO_RUNTIME_ERR_INVALID_STATE;
    if (can_accept_run() && caller_device_buffers_.has_retained_caller_allocation()) {
        if (execution_mode_latch_.latched_mode() != SIMPLER_MODE_PROGRAM) return PTO_RUNTIME_ERR_INVALID_STATE;
        // Only the Program owner can retire storage with unproven device use.
        note_device_unusable(PTO_RUNTIME_ERR_INVALID_STATE);
    }
    // Fatal teardown stops host readers even while their backing remains held.
    if (can_accept_run() && prepared_storage_in_use()) return PTO_RUNTIME_ERR_INVALID_STATE;
    auto retire_released = [&] {
        caller_device_buffers_.retire_released_caller_allocations([&](void *base) {
            return mem_alloc_.tracks_allocation(base);
        });
    };
    if (device_id_ == -1) {
        if (caller_storage_requires_close()) {
            if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
            const int release_rc = mem_alloc_.finalize_callers();
            retire_released();
            if (requires_device_reset(release_rc)) note_device_unusable(release_rc);
            if (release_rc != 0) return release_rc;
        }
        return finalize_unbound();
    }
    const int rc = validate_current_context();
    if (rc != 0) return rc;
    // A feedback job borrows the framework context. Join before an arch teardown
    // can abandon a poisoned context or release its storage. Poll never joins.
    drain_calendar_feedback();
    const int close_rc = finalize_impl();
    retire_released();
    if ((close_rc == 0 || device_id_ == -1) && can_accept_run() && !terminal_reset_confirmed()) {
        device_unusable_observed_.store(false, std::memory_order_release);
    }
    return close_rc;
}

int DeviceRunnerBase::configure_aicore_op_timeout() {
    uint64_t actual_timeout = 0;
    int rc = aclrtSetOpExecuteTimeOutV2(timeout_config_.op_execute_timeout_us, &actual_timeout);
    if (rc != 0) {
        std::ostringstream error;
        error << "aclrtSetOpExecuteTimeOutV2(" << timeout_config_.op_execute_timeout_us << " us) failed with code "
              << rc << ". Check the ACL error and " << SIMPLER_OP_EXECUTE_TIMEOUT_US_ENV
              << "; close the Worker or finalize the owned context before retrying initialization.";
        initialization_error_ = error.str();
        LOG_ERROR("%s", initialization_error_.c_str());
        return rc;
    }
    timeout_config_.actual_op_execute_timeout_us = actual_timeout;
    const int32_t scheduler_timeout_ms = timeout_config_.scheduler_timeout_ms != 0 ?
                                             timeout_config_.scheduler_timeout_ms :
                                             PLATFORM_SCHEDULER_TIMEOUT_MS;
    const RuntimeTimeoutConfig actual_config{
        actual_timeout, timeout_config_.stream_sync_timeout_ms, scheduler_timeout_ms
    };
    const auto order_status = validate_runtime_timeout_order(actual_config);
    if (order_status != RuntimeTimeoutOrderStatus::OK) {
        std::ostringstream warning;
        warning << "Configured timeout ordering warning: " << runtime_timeout_order_status_name(order_status)
                << " (scheduler=" << scheduler_timeout_ms
                << " ms, requested_op_execute=" << timeout_config_.op_execute_timeout_us
                << " us, actual_op_execute=" << actual_timeout
                << " us, stream_sync=" << timeout_config_.stream_sync_timeout_ms << " ms). ";
        switch (order_status) {
        case RuntimeTimeoutOrderStatus::OP_EXECUTE_NOT_BELOW_STREAM_SYNC:
            warning << "Increase " << SIMPLER_STREAM_SYNC_TIMEOUT_MS_ENV << " above the API-reported operator timeout.";
            break;
        case RuntimeTimeoutOrderStatus::SCHEDULER_NOT_BELOW_OP_EXECUTE:
            warning << "Lower " << SIMPLER_SCHEDULER_TIMEOUT_MS_ENV << " or adjust "
                    << SIMPLER_OP_EXECUTE_TIMEOUT_US_ENV << " and recheck the API-reported value.";
            break;
        case RuntimeTimeoutOrderStatus::STREAM_SYNC_NOT_COVERING_SCHEDULER_GUARD:
            warning << "Increase " << SIMPLER_STREAM_SYNC_TIMEOUT_MS_ENV << " above "
                    << SIMPLER_SCHEDULER_TIMEOUT_MS_ENV << " plus " << RUNTIME_TIMEOUT_SCHEDULER_ARMING_GUARD_MS
                    << " ms.";
            break;
        case RuntimeTimeoutOrderStatus::OK:
            break;
        }
        warning << " Continuing initialization; budgets unchanged.";
        LOG_WARN("%s", warning.str().c_str());
    }
    LOG_INFO(
        "aclrtSetOpExecuteTimeOutV2: requested=%llu us, actual=%llu us",
        (unsigned long long)timeout_config_.op_execute_timeout_us, (unsigned long long)actual_timeout
    );
    return 0;
}

int DeviceRunnerBase::ensure_device_initialized() {
    if (execution_mode_latch().is_kernel()) {
        return validate_kernel_context_ready();
    }
    return initialize_program_device();
}

int DeviceRunnerBase::validate_kernel_context_ready() {
    if (!kernel_exec_state_.accepts_dispatch() || !aicpu_runtime_registered_ || !aicpu_initialized_) {
        return PTO_RUNTIME_ERR_INVALID_STATE;
    }
    // Kernel init already completed the cold control-stream work. Run
    // preparation neither creates program streams nor binds a device.
    return enter_run_thread();
}

int DeviceRunnerBase::initialize_program_device() {
    // Attach the current thread to the device (device_id_ was set in
    // attach_current_thread() during simpler_init) and create the persistent
    // AICPU/AICore streams. Streams live for the DeviceRunner's lifetime and
    // are destroyed in finalize().
    int rc = attach_current_thread(device_id_);
    if (rc != 0) {
        return rc;
    }
    device_unusable_observed_.store(!can_accept_run(), std::memory_order_release);

    // The point this runner is bound to a device is the point it wants to hear
    // about that device's faults. A failed install is not fatal: the callback
    // is a reporting channel today, and nothing decides a run from it.
    (void)acquire_device_fault_monitor();

    if (retired_bootstrap_stream_ != nullptr) {
        if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
        const int destroy_rc = static_cast<int>(rtStreamDestroy(retired_bootstrap_stream_));
        if (destroy_rc == 0) {
            retired_bootstrap_stream_ = nullptr;
        } else {
            if (requires_device_reset(destroy_rc)) note_device_unusable(destroy_rc);
            return destroy_rc;
        }
    }

    bool aicpu_created_here = false;
    bool aicore_created_here = false;
    if (stream_aicpu_ == nullptr) {
        rc = rtStreamCreate(&stream_aicpu_, 0);
        if (rc != 0) {
            LOG_ERROR("rtStreamCreate (AICPU) failed: %d", rc);
            ACL_LOG_ERROR_DETAIL(rc);
            if (requires_device_reset(rc)) note_device_unusable(rc);
            return rc;
        }
        aicpu_created_here = true;
    }
    if (stream_aicore_ == nullptr) {
        rc = rtStreamCreate(&stream_aicore_, 0);
        if (rc != 0) {
            LOG_ERROR("rtStreamCreate (AICore) failed: %d", rc);
            ACL_LOG_ERROR_DETAIL(rc);
            // Roll back only the AICPU stream we just created, not a
            // pre-existing persistent one.
            if (requires_device_reset(rc) || !can_accept_run()) {
                note_device_unusable(rc);
                if (aicpu_created_here) retired_bootstrap_stream_ = std::exchange(stream_aicpu_, nullptr);
                return rc;
            }
            if (aicpu_created_here) {
                const int destroy_rc = static_cast<int>(rtStreamDestroy(stream_aicpu_));
                if (destroy_rc == 0) {
                    stream_aicpu_ = nullptr;
                } else {
                    // Retain the failed handle out of `stream_aicpu_` so a retry
                    // cannot reuse it as healthy and close/init can retry it.
                    retired_bootstrap_stream_ = std::exchange(stream_aicpu_, nullptr);
                    if (requires_device_reset(destroy_rc)) {
                        note_device_unusable(destroy_rc);
                        return destroy_rc;
                    }
                }
            }
            return rc;
        }
        aicore_created_here = true;
    }
    if (aicpu_created_here || aicore_created_here) {
        LOG_INFO("DeviceRunner: device=%d set, streams created", device_id_);
    }

    // Latch the AICore stream's block_dim ceiling. resolve_block_dim() is then
    // pure arithmetic and can run before any per-run stream work.
    if (max_block_dim_ == 0) {
        max_block_dim_ = query_max_block_dim(stream_aicore_, &max_cube_cores_, &max_vector_cores_);
        LOG_INFO(
            "DeviceRunner: device=%d max_block_dim=%d (cube=%u, vector=%u)", device_id_, max_block_dim_,
            max_cube_cores_, max_vector_cores_
        );
    }

    rc = ensure_aicpu_runtime_registered(stream_aicpu_);
    if (rc != 0) return rc;

    // Before the AICPU init launch: that launch is what publishes the workspace
    // addresses, and it happens once.
    rc = ensure_dma_workspace_provisioned();
    if (rc != 0) return rc;

    rc = ensure_aicpu_initialized(stream_aicpu_);
    if (rc != 0) return rc;

    return ensure_dma_workspace_warmed();
}

int DeviceRunnerBase::init_kernel_context(int device_id) {
    int rc = adopt_borrowed_device(device_id);
    if (rc != 0) return rc;
    device_unusable_observed_.store(!can_accept_run(), std::memory_order_release);

    // Internal arenas belong to this runner even though the RTS context is
    // caller-owned. The ledger and optional limit precede device allocations.
    rc = install_staged_workspace();
    clear_staged_workspace();
    if (rc != 0) return rc;

    rc = kernel_exec_state_.initialize(device_id_, make_onboard_kernel_context_ops());
    if (rc != 0) {
        LOG_ERROR("init_kernel_context: context stream/event creation failed: %d", rc);
        return rc;
    }

    rtStream_t control_stream = static_cast<rtStream_t>(kernel_exec_state_.hidden_stream(KernelStreamKind::Aicpu));
    rtStream_t aicore_stream = static_cast<rtStream_t>(kernel_exec_state_.hidden_stream(KernelStreamKind::Aicore));

    // Same latch as the program path: resolve_block_dim() is pure arithmetic
    // once this holds.
    if (max_block_dim_ == 0) {
        max_block_dim_ = query_max_block_dim(aicore_stream, &max_cube_cores_, &max_vector_cores_);
        LOG_INFO(
            "DeviceRunner: kernel context device=%d max_block_dim=%d (cube=%u, vector=%u)", device_id_, max_block_dim_,
            max_cube_cores_, max_vector_cores_
        );
    }

    rc = ensure_aicpu_runtime_registered(control_stream);
    if (rc != 0) return rc;

    // The async-DMA workspace is program mode's SDMA channel; kernel mode
    // provisions none, so this launch publishes the all-zero addresses that
    // mean "that engine is unavailable".
    rc = ensure_aicpu_initialized(control_stream);
    if (rc != 0) return rc;
    rc = ensure_aicore_binary_registered();
    if (rc != 0) return rc;
    rc = prepare_kernel_arch_context(control_stream);
    if (rc != 0) return rc;
    // Keep the initial capture slots ready before recording. The directory
    // can be much larger than the number of runs the device can actually hold.
    const auto bootstrap = std::min<size_t>(submission_storage_.size(), kDefaultRunResourceSets);
    for (size_t slot = 0; slot < bootstrap; ++slot) {
        rc = prepare_submission_slot_resources(static_cast<uint32_t>(slot));
        if (rc != 0) {
            if (requires_device_reset(rc)) note_device_unusable(rc);
            return rc;
        }
        auto stopped = [](void *ctx) -> bool {
            return !static_cast<DeviceRunnerBase *>(ctx)->can_accept_run();
        };
        rc = reserve_slot_runtime_args(
            kernel_runtime_, mem_alloc_, submission_storage_[slot]->args, 0, allocate_rt_pinned_host, stopped, this
        );
        if (rc != 0) {
            if (requires_device_reset(rc)) note_device_unusable(rc);
            return rc;
        }
    }
    return 0;
}

int DeviceRunnerBase::prepare_spare_submission_storage() {
    auto control_stream = kernel_exec_state_.hidden_stream(KernelStreamKind::Aicpu);
    // Two spare generations cover the first two replacements across all slots.
    // Further retained models use the ordinary on-demand allocation path.
    constexpr size_t spare_count = 2;
    spare_submission_storage_.reserve(spare_count);
    for (size_t i = 0; i < spare_count; ++i) {
        auto storage = make_submission_storage();
        auto &args = storage->args;
        int alloc_rc = 0;
        auto *allocated = static_cast<RuntimeSharedState *>(mem_alloc_.alloc(sizeof(RuntimeSharedState), &alloc_rc));
        if (requires_device_reset(alloc_rc)) {
            note_device_unusable(alloc_rc);
            return alloc_rc;
        }
        if (allocated == nullptr) break;
        if (alloc_rc != 0) {
            if (can_accept_run()) {
                const int free_rc = mem_alloc_.free(allocated);
                if (requires_device_reset(free_rc)) {
                    note_device_unusable(free_rc);
                    return free_rc;
                }
            }
            return alloc_rc;
        }
        args.shared_state = allocated;
        args.shared_state_generation = next_shared_state_generation();
        spare_submission_storage_.push_back(std::move(storage));
        constexpr size_t bytes = offsetof(RuntimeSharedState, teardown_gates);
        if constexpr (PLATFORM_BATCH_SPARE_WORKER_CLEARS) {
            const int rc = aclrtMemsetAsync(args.shared_state, bytes, 0, bytes, control_stream);
            if (rc != 0) {
                if (requires_device_reset(rc)) note_device_unusable(rc);
                return rc;
            }
            args.private_initialization_pending = true;
        } else {
            const int rc = aclrtMemset(args.shared_state, bytes, 0, bytes);
            if (rc != 0) {
                if (requires_device_reset(rc)) note_device_unusable(rc);
                return rc;
            }
            args.workers_initialized = true;
        }
    }
    if constexpr (PLATFORM_BATCH_SPARE_WORKER_CLEARS) {
        if (spare_submission_storage_.empty()) return 0;
        const int rc = aclrtSynchronizeStreamWithTimeout(control_stream, timeout_config_.stream_sync_timeout_ms);
        if (rc != 0) {
            if (requires_device_reset(rc)) note_device_unusable(rc);
            return rc;
        }
        for (auto &storage : spare_submission_storage_) {
            storage->args.private_initialization_pending = false;
            storage->args.workers_initialized = true;
        }
    }
    return 0;
}

int DeviceRunnerBase::prepare_kernel_callable(int32_t callable_id) {
    rtStream_t control_stream = static_cast<rtStream_t>(kernel_exec_state_.hidden_stream(KernelStreamKind::Aicpu));
    if (control_stream == nullptr) {
        LOG_ERROR("prepare_kernel_callable: no live kernel context");
        return PTO_RUNTIME_ERR_INVALID_STATE;
    }

    int rc = register_callable_on_device(callable_id, control_stream);
    if (rc != 0) return rc;

    return kernel_exec_state_.mark_ready_enqueued();
}

/**
 * Distance from a GM address to its nocache alias on `device_id`, or 0.
 *
 * The device maps each page twice, once cached and once not, and the driver owns
 * that layout — so the distance is a per-device value only it can report, never a
 * constant a caller may bake in. A kernel adds it to a base address to reach the
 * uncached mapping.
 *
 * Every failure yields 0, which is the value that leaves loads cached, because
 * the kernel's `addr + 0` is the ordinary address. A device without the alias
 * answers ACL_ERROR_RT_FEATURE_NOT_SUPPORT, and that is not a defect: the alias
 * is an L2 optimization, so its absence costs bandwidth, not correctness.
 */
int DeviceRunnerBase::ensure_aicpu_initialized(rtStream_t control_stream) {
    if (aicpu_initialized_) {
        return 0;
    }

    InitArgs init_args{};
    init_args.device_id = static_cast<uint32_t>(device_id_);
    // The device threshold is set here and never again: this entry launches once
    // per Worker, so a later host-side set_level does not reach the AICPU. That is
    // the intended contract, not a missing refresh — recreate the Worker to change
    // it. docs/logging.md records why.
    init_args.log_level = static_cast<uint32_t>(HostLogger::get_instance().level());
    // Per-device scheduler watchdog override, resolved once at attach into
    // timeout_config_. 0 -> the AICPU scheduler keeps its compile-time default.
    init_args.scheduler_timeout_ms = timeout_config_.scheduler_timeout_ms;
    // Publish once to the resident AICPU before any kernel can use the workspace.
    for (int kind = 0; kind < DMA_WORKSPACE_KIND_COUNT; ++kind) {
        init_args.dma_workspace_addr[kind] = dma_workspace_addr_[kind];
    }
    fill_init_arch_fields(init_args);

    LOG_INFO("=== launch_aicpu_payload %s ===", host::KernelNames::InitName);
    int rc = launch_aicpu_payload(
        control_stream, &init_args, sizeof(init_args), host::KernelNames::InitName, /*aicpu_num=*/1
    );
    if (rc != 0) {
        LOG_ERROR("ensure_aicpu_initialized: launch_aicpu_payload failed: %d", rc);
        return rc;
    }

    rc = aclrtSynchronizeStreamWithTimeout(control_stream, PLATFORM_STREAM_SYNC_TIMEOUT_MS);
    if (rc != 0) {
        LOG_ERROR("ensure_aicpu_initialized: stream sync failed: %d (device_id=%d)", rc, device_id_);
        return rc;
    }
    trace_clock_samples(control_stream, device_id_, /*phase=*/0);
    aicpu_initialized_ = true;
    return 0;
}

int DeviceRunnerBase::ensure_aicpu_runtime_registered(rtStream_t control_stream) {
    // Registration and entry handles remain usable until loader finalization.
    if (aicpu_runtime_registered_) {
        return 0;
    }

    // The control stream is what the bootstrap launch rides; a context that
    // has not created one yet has no device to bootstrap on.
    if (control_stream == nullptr) {
        LOG_ERROR("Device not set before registering the AICPU runtime");
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    if (dispatcher_so_binary_.empty()) {
        LOG_ERROR(
            "DeviceRunner: dispatcher SO bytes not provided; pass dispatcher_path through ChipWorker.init "
            "(RuntimeBinaries.dispatcher_path)"
        );
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    // One-shot bootstrap: libaicpu_extend_kernels invokes our dispatcher,
    // which writes the runtime AICPU SO bytes to
    // simpler_inner_<fp>_<device_id>.so in the device-side preinstall path.
    // CANN owns the dispatcher load/cache. Subsequent per-task AICPU
    // launches resolve symbols via rtsBinaryLoadFromFile + rtsFuncGetByName +
    // rtsLaunchCpuKernel directly against the preinstall file.
    int rc = load_aicpu_op_.BootstrapDispatcher(
        dispatcher_so_binary_.data(), dispatcher_so_binary_.size(), aicpu_so_binary_.data(), aicpu_so_binary_.size(),
        control_stream, device_id_
    );
    if (rc != 0) {
        LOG_ERROR("LoadAicpuOp::BootstrapDispatcher failed: %d", rc);
        return rc;
    }
    LOG_INFO("DeviceRunner: inner SO uploaded to preinstall via dispatcher bootstrap");

    // JSON-register the inner SO and resolve its runtime entry handles. The
    // runtime reports any AICPU entries it exports beyond the base set so the
    // loader stays runtime-agnostic.
    std::vector<std::string> extra_symbols;
    size_t extra_count = 0;
    const char *const *extra = runtime_extra_aicpu_symbols(&extra_count);
    for (size_t i = 0; i < extra_count && extra != nullptr; ++i) {
        if (extra[i] != nullptr) extra_symbols.emplace_back(extra[i]);
    }
    rc = load_aicpu_op_.Init(extra_symbols);
    if (rc != 0) {
        LOG_ERROR("LoadAicpuOp::Init failed: %d", rc);
        return rc;
    }
    LOG_INFO("DeviceRunner: inner SO registered (runtime entry handles ready)");

    // Release host bytes — bootstrap is done. Per-task launches go through
    // the cached rtFuncHandle owned by LoadAicpuOp; dispatcher SO bytes are
    // never referenced again; the aicpu kernel SO's host buffer is no longer
    // needed either (we used to H2D it through AicpuSoInfo as a CANN-internal
    // bookkeeping workaround; that's gone).
    dispatcher_so_binary_.clear();
    dispatcher_so_binary_.shrink_to_fit();
    aicpu_so_binary_.clear();
    aicpu_so_binary_.shrink_to_fit();

    aicpu_runtime_registered_ = true;
    LOG_INFO("DeviceRunner: AICPU runtime registered");
    return 0;
}

int DeviceRunnerBase::query_max_block_dim(rtStream_t stream, uint32_t *out_cube, uint32_t *out_vector) {
    uint32_t cube_limit = 0, vector_limit = 0;
    bool got_limits = (aclrtGetStreamResLimit(stream, ACL_RT_DEV_RES_CUBE_CORE, &cube_limit) == ACL_ERROR_NONE) &&
                      (aclrtGetStreamResLimit(stream, ACL_RT_DEV_RES_VECTOR_CORE, &vector_limit) == ACL_ERROR_NONE) &&
                      cube_limit > 0 && vector_limit > 0;
    if (out_cube != nullptr) *out_cube = got_limits ? cube_limit : 0;
    if (out_vector != nullptr) *out_vector = got_limits ? vector_limit : 0;
    if (got_limits) {
        // Cap by PLATFORM_MAX_BLOCKDIM as well: runtime handshake/scheduler
        // arrays are statically sized to RUNTIME_MAX_WORKER (= PLATFORM_MAX_BLOCKDIM
        // * PLATFORM_CORES_PER_BLOCKDIM), so even if ACL reports more cores
        // than the platform cap we must not exceed it.
        int from_stream = static_cast<int>(
            std::min(cube_limit / PLATFORM_AIC_CORES_PER_BLOCKDIM, vector_limit / PLATFORM_AIV_CORES_PER_BLOCKDIM)
        );
        return std::min(from_stream, PLATFORM_MAX_BLOCKDIM);
    }
    return PLATFORM_MAX_BLOCKDIM;
}

void DeviceRunnerBase::log_run_failure(const PreparedExecution &prepared, int rc) const {
    const int32_t cid = prepared.runtime != nullptr ? prepared.runtime->get_active_callable_id() : -1;
    const auto callable = callables_.find(cid);
    const uint64_t chip_hash = callable != callables_.end() ? callable->second.chip_buffer_hash : 0;
    const auto image = chip_callable_buffers_.find(chip_hash);
    const uint64_t chip_dev = image != chip_callable_buffers_.end() ? image->second.chip_dev : 0;
    LOG_ERROR(
        "Run device failure: device=%d runner=%p rc=%d generation=%lu dispatch_id=%lu "
        "pipeline_slot=%u cid=%d chip_hash=0x%lx chip_dev=0x%lx runtime_args=%p",
        device_id_, static_cast<const void *>(this), rc, prepared.identity.generation, prepared.identity.dispatch_id,
        prepared.pipeline_slot, cid, chip_hash, chip_dev,
        prepared.kernel_args.args.runtime_descriptor_bytes == 0 ?
            static_cast<void *>(prepared.kernel_args.args.runtime_args) :
            nullptr
    );
}

void DeviceRunnerBase::print_handshake_results(const KernelArgsHelper &kernel_args, int worker_count) {
    // Every consumer of this copy is a DEBUG record below, so the threshold
    // decides whether the D2H happens at all, not just whether it is printed.
    if (!HostLogger::get_instance().is_enabled(simpler::log::LogLevel::DEBUG)) {
        return;
    }
    if (stream_aicpu_ == nullptr || worker_count <= 0 || kernel_args.shared_state() == nullptr) {
        return;
    }

    // Allocate temporary buffer to read handshake data from device
    std::vector<Handshake> workers(worker_count);
    size_t total_size = sizeof(Handshake) * static_cast<size_t>(worker_count);
    int rc =
        rtMemcpy(workers.data(), total_size, kernel_args.shared_state()->workers, total_size, RT_MEMCPY_DEVICE_TO_HOST);
    if (rc != 0) {
        // The buffer holds no device content on this path, so it is not
        // printed. A diagnostic read carries no run verdict.
        LOG_WARN("rtMemcpy(handshake results) D2H failed: %d", rc);
        return;
    }

    LOG_DEBUG("Handshake results for %d cores:", worker_count);
    for (int i = 0; i < worker_count; i++) {
        LOG_DEBUG(
            "  Core %d: aicore_done=%d aicpu_ready=%d task=0x%lx", i, workers[i].aicore_done, workers[i].aicpu_ready,
            static_cast<uint64_t>(workers[i].task)
        );
    }
}

// =============================================================================
// Group D — chip-callable upload + per-callable_id registration
// =============================================================================

uint64_t DeviceRunnerBase::upload_chip_callable_buffer(const ChipCallable *callable) {
    if (callable == nullptr) {
        return 0;
    }
    // The upload allocates and copies; it needs a bound device and nothing
    // else. A kernel-mode context has no stream_aicpu_ — its AICPU stream
    // belongs to KernelExecutionState — so the stream is not the precondition
    // to test here.
    if (device_id_ < 0) {
        LOG_ERROR("No device bound before upload_chip_callable_buffer()");
        return 0;
    }

    const int32_t invalid_child = chip_callable_first_child_without_hardware_alignment(*callable);
    if (invalid_child >= 0) {
        LOG_ERROR(
            "Chip callable child func_id=%d is missing valid hardware text alignment; use extract_text_section()",
            callable->child_func_id(invalid_child)
        );
        return 0;
    }

    ChipCallableLayout layout{};
    try {
        layout = compute_chip_callable_layout(callable);
    } catch (const std::invalid_argument &error) {
        LOG_ERROR("Invalid ChipCallable registration: %s", error.what());
        return 0;
    }

    // Content-hash dedup: identical bytes → return cached chip_dev.
    auto it = chip_callable_buffers_.find(layout.content_hash);
    if (it != chip_callable_buffers_.end() && it->second.release_pending) {
        // Present only as a retained owner of a block whose release failed, so
        // it names nothing a caller may use. Refuse rather than hand out an
        // address whose contents are gone or never arrived; the retry that
        // frees it runs at close.
        LOG_ERROR("Chip callable hash=0x%lx names a block awaiting release retry; upload refused", layout.content_hash);
        return 0;
    }
    if (it != chip_callable_buffers_.end()) {
        it->second.refcount++;
        LOG_DEBUG(
            "Chip callable dedup hit: chip_dev=0x%lx, size=%zu, hash=0x%lx, refcount=%d", it->second.chip_dev,
            it->second.total_size, layout.content_hash, it->second.refcount
        );
        return it->second.chip_dev;
    }

    // Only a device consumer needs a table after the aligned callable.
    // The two 32-bit image extents and the bounded table fit in size_t.
    static_assert(sizeof(size_t) >= 8, "the chip-callable tail sizing below assumes a 64-bit size_t");
    static_assert(
        static_cast<uint64_t>(offsetof(ChipCallable, storage_)) + UINT32_MAX + UINT32_MAX +
                CoreCallable::binary_data_offset() + CALLABLE_ALIGN + CALLABLE_MAX_BINARY_ALIGN +
                static_cast<uint64_t>(CHIP_MAX_FUNC_ID) * sizeof(uint64_t) <
            static_cast<uint64_t>(SIZE_MAX),
        "a ChipCallable plus alignment headroom and its object table must not overflow size_t"
    );
    if (!is_valid_callable_binary_align(layout.max_code_align)) {
        LOG_ERROR("Chip callable declares unsupported code alignment=%u", layout.max_code_align);
        return 0;
    }
    uint32_t table_len = 0;
    int32_t bad_func_id = 0;
    if (!chip_callable_table_length(callable, CHIP_MAX_FUNC_ID, &table_len, &bad_func_id)) {
        LOG_ERROR("Chip callable declares func_id=%d outside [0, %d)", bad_func_id, CHIP_MAX_FUNC_ID);
        return 0;
    }
    const size_t table_bytes = static_cast<size_t>(table_len) * sizeof(uint64_t);
    constexpr size_t mask = CALLABLE_ALIGN - 1;
    const size_t object_table_off = (layout.total_size + mask) & ~mask;
    const size_t payload_size =
        Runtime::USES_DEVICE_CALLABLE_TABLE ? object_table_off + table_bytes : layout.total_size;
    const AlignedChipCallableAlloc alloc_plan =
        compute_aligned_chip_callable_alloc(payload_size, layout.max_code_align);

    // Every host allocation this upload needs is taken before the device one,
    // so no allocation that can throw sits between the device block's creation
    // and the publication that gives it an owner. What runs in between — the
    // scratch fill, the patch, the table fill and the copy — allocates nothing.
    std::vector<uint8_t> scratch(payload_size);
    std::vector<uint64_t> object_table(table_len, 0);
    std::vector<ArgsDumpSignature> dump_signatures;
    if constexpr (!Runtime::USES_DEVICE_CALLABLE_TABLE) {
        dump_signatures.resize(table_len);
        for (int32_t i = 0; i < callable->child_count(); ++i)
            dump_signatures[callable->child_func_id(i)] = ArgsDumpSignature::encode(callable->child(i));
    }
    auto input_cache_proofs = chip_callable_input_cache_proofs(callable, table_len);

    void *gm_addr = mem_alloc_.alloc(alloc_plan.alloc_bytes);
    if (gm_addr == nullptr) {
        LOG_ERROR("Failed to allocate device GM for ChipCallable buffer (size=%zu)", alloc_plan.alloc_bytes);
        return 0;
    }
    const uint64_t raw_dev = reinterpret_cast<uint64_t>(gm_addr);
    assert((raw_dev & (CALLABLE_ALIGN - 1)) == 0 && "device alloc must be CALLABLE_ALIGN-byte aligned");

    // Ownership of the device block until the map entry has it. Only the
    // publication below can still fail once the copy has succeeded, and it
    // allocates a map node; this releases the block if it does. The
    // copy-failure path keeps its own rollback, because that is the one that
    // can retain a reportable owner — an allocation this guard must not make,
    // since it also runs while an exception is propagating.
    bool published = false;
    auto block_guard = RAIIScopeGuard([&]() {
        if (published) return;
        if (mem_alloc_.free(gm_addr) != 0) {
            LOG_ERROR("Upload rollback: free of alloc_base=%p failed — block leaks until device reset", gm_addr);
        }
    });

    uint64_t chip_dev = 0;
    if (!align_chip_callable_device_base(raw_dev, alloc_plan.block_align, &chip_dev) || chip_dev < raw_dev ||
        payload_size > alloc_plan.alloc_bytes - static_cast<size_t>(chip_dev - raw_dev) ||
        (chip_dev & (alloc_plan.block_align - 1)) != 0) {
        LOG_ERROR(
            "Failed to align ChipCallable device base (raw_dev=0x%lx, block_align=%zu, alloc_bytes=%zu)", raw_dev,
            alloc_plan.block_align, alloc_plan.alloc_bytes
        );
        return 0;
    }

    // Fill the host scratch with each child's resolved_addr_ fixed up to the
    // device-side address of that child's binary code (so the AICPU dispatch
    // path's `reinterpret_cast<CoreCallable*>(addr)->resolved_addr()` lands
    // on the right device offset).
    copy_chip_callable_image(callable, layout.total_size, scratch.data());
    patch_chip_callable_scratch_for_device(callable, layout, chip_dev, scratch.data());
    if (!chip_callable_scratch_entries_are_aligned(reinterpret_cast<const ChipCallable *>(scratch.data()))) {
        LOG_ERROR(
            "Chip callable child code address violates required ELF alignment (chip_dev=0x%lx, block_align=%zu)",
            chip_dev, alloc_plan.block_align
        );
        return 0;
    }

    chip_callable_fill_object_table(callable, layout, chip_dev, table_len, object_table.data());
    if (Runtime::USES_DEVICE_CALLABLE_TABLE && table_len)
        std::memcpy(scratch.data() + object_table_off, object_table.data(), table_bytes);

    int rc = rtMemcpy(
        reinterpret_cast<void *>(chip_dev), payload_size, scratch.data(), payload_size, RT_MEMCPY_HOST_TO_DEVICE
    );
    if (rc != 0) {
        LOG_ERROR("rtMemcpy chip callable H2D failed: %d", rc);
        ACL_LOG_ERROR_DETAIL(rc);
        // Nothing owns this block yet — the map entry is added below — so a
        // failed release on the retaining path has to record one, or the
        // allocation is reachable only through `MemoryAllocator`, whose
        // finalize() retires runtime-owned records even when rtFree fails. The entry
        // goes in with refcount zero: it names a block to retry releasing, not
        // a callable anyone can use.
        if (mem_alloc_.free(gm_addr) != 0) {
            if (retains_failed_callable_release()) {
                LOG_ERROR(
                    "Upload rollback: free of chip_dev=0x%lx failed — retaining ownership for retry at close", chip_dev
                );
                chip_callable_buffers_.emplace(
                    layout.content_hash,
                    ChipCallableBuffer{chip_dev, gm_addr, alloc_plan.alloc_bytes, 0, /*release_pending=*/true}
                );
            } else {
                LOG_ERROR("Upload rollback: free of chip_dev=0x%lx failed — block leaks until device reset", chip_dev);
            }
        }
        block_guard.dismiss();
        return 0;
    }
    mark_run_streams_stale();

    // One publication point. The entry is inserted with no tables and the
    // vectors moved in afterwards through `std::vector`'s noexcept move
    // assignment, so the insertion is the last thing that can fail and no
    // caller can reach a published entry whose tables are missing.
    ChipCallableBuffer retained{chip_dev, gm_addr, alloc_plan.alloc_bytes, 1};
    retained.table_len = table_len;
    if (Runtime::USES_DEVICE_CALLABLE_TABLE && table_len) retained.object_table_dev = chip_dev + object_table_off;
    auto inserted = chip_callable_buffers_.emplace(layout.content_hash, std::move(retained));
    inserted.first->second.object_table = std::move(object_table);
    inserted.first->second.dump_signatures = std::move(dump_signatures);
    inserted.first->second.input_cache_proofs = std::move(input_cache_proofs);
    published = true;
    LOG_DEBUG(
        "Uploaded chip callable: chip_dev=0x%lx, size=%zu, block_align=%zu, child_count=%d, table_len=%u, hash=0x%lx",
        chip_dev, payload_size, alloc_plan.block_align, callable->child_count(), table_len, layout.content_hash
    );
    log_callable_image(
        device_id_, this, layout.content_hash,
        {raw_dev, chip_dev, alloc_plan.alloc_bytes, payload_size, alloc_plan.block_align},
        *reinterpret_cast<const ChipCallable *>(scratch.data())
    );
    return chip_dev;
}

int DeviceRunnerBase::release_chip_callable_buffer(uint64_t hash) {
    if (hash == 0) {
        return 0;
    }
    auto it = chip_callable_buffers_.find(hash);
    if (it == chip_callable_buffers_.end()) {
        LOG_WARN("release_chip_callable_buffer: hash=0x%lx not found", hash);
        return 0;
    }
    if (it->second.release_pending || --it->second.refcount <= 0) {
        it->second.refcount = 0;
        it->second.release_pending = retains_failed_callable_release();
        // On the retaining path the map entry is the only reportable owner of
        // this runtime-owned allocation: `MemoryAllocator::finalize()` removes its record
        // even when rtFree fails, so erasing on a failed free would leave the
        // block with no owner able to retry it, and the next close would report
        // success over a live allocation. The refcount stays at zero, so a later
        // release or finalize retries the free rather than double-counting it.
        const int free_rc = mem_alloc_.free(it->second.allocation_ptr());
        if (free_rc != 0 && retains_failed_callable_release()) {
            LOG_ERROR(
                "release_chip_callable_buffer: free of chip_dev=0x%lx failed: %d — retaining ownership for retry",
                it->second.chip_dev, free_rc
            );
            return free_rc;
        }
        if (free_rc != 0) {
            LOG_ERROR(
                "release_chip_callable_buffer: free of chip_dev=0x%lx failed: %d — block leaks until device reset",
                it->second.chip_dev, free_rc
            );
        } else {
            LOG_TIMING(
                "Callable image freed: device=%d runner=%p chip_hash=0x%lx chip_dev=0x%lx alloc_bytes=%zu", device_id_,
                static_cast<void *>(this), hash, it->second.chip_dev, it->second.total_size
            );
        }
        chip_callable_buffers_.erase(it);
        return free_rc;
    }
    return 0;
}

int DeviceRunnerBase::validate_active_callable(const Runtime &runtime) const {
    const int32_t cid = runtime.get_active_callable_id();
    if (cid < 0) {
        LOG_ERROR("validate_active_callable: no active callable_id; registered-callable flow required");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (callables_.find(cid) == callables_.end()) {
        LOG_ERROR("validate_active_callable: callable_id=%d not registered", cid);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    return 0;
}

int DeviceRunnerBase::commit_device_register(int32_t cid) {
    auto it = callables_.find(cid);
    if (it == callables_.end()) {
        LOG_ERROR("commit_device_register: callable_id=%d not registered", cid);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    const auto &state = it->second;
    if (state.host_dlopen_handle != nullptr) {
        return 0;
    }
    const bool inserted = aicpu_seen_callable_ids_.insert(cid).second;
    if (inserted) {
        ++aicpu_dlopen_total_;
        LOG_INFO("AICPU callable load committed cid=%d (count=%zu)", cid, aicpu_dlopen_total_);
    }
    return 0;
}

int DeviceRunnerBase::launch_device_register(int32_t callable_id) {
    auto it = callables_.find(callable_id);
    if (it == callables_.end()) {
        LOG_ERROR("launch_device_register: callable_id=%d not registered", callable_id);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (it->second.host_dlopen_handle != nullptr) {
        return 0;
    }

    const int rc = ensure_device_initialized();
    if (rc != 0) {
        LOG_ERROR("launch_device_register: ensure_device_initialized failed: %d", rc);
        return rc;
    }
    rtStream_t control_stream = static_cast<rtStream_t>(kernel_exec_state_.hidden_stream(KernelStreamKind::Aicpu));
    if (control_stream == nullptr) control_stream = stream_aicpu_;
    return register_callable_on_device(callable_id, control_stream);
}

// Existing registration counts describe the signature constraint, not
// necessarily the number of values that a Program invocation supplies.
static simpler::tmr::EntryCallableIdentity callable_entry_identity(
    int32_t callable_id, uint64_t generation, const std::vector<ArgDirection> &signature, bool strict
) {
    if (!strict) return {callable_id, generation, TMR_UNCONSTRAINED_ENTRY_COUNT, TMR_UNCONSTRAINED_ENTRY_COUNT};
    uint32_t tensors = 0, scalars = 0;
    for (const auto direction : signature) {
        if (direction == ArgDirection::SCALAR) ++scalars;
        else ++tensors;
    }
    return {callable_id, generation, tensors, scalars};
}

int DeviceRunnerBase::register_callable_on_device(int32_t callable_id, rtStream_t control_stream) {
    auto it = callables_.find(callable_id);
    if (it == callables_.end()) {
        LOG_ERROR("register_callable_on_device: callable_id=%d not registered", callable_id);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (it->second.host_dlopen_handle != nullptr) {
        return 0;
    }
    int rc = 0;

    // Build the orch-SO descriptor straight from CallableState — no full
    // Runtime H2D as the old prewarm path did. Registration always (re)dlopens
    // the SO device-side, so there is no per-callable "new?" bit to carry.
    const CallableState &state = it->second;
    RegisterCallableArgs reg_args{};
    reg_args.active_callable_id = callable_id;
    reg_args.dev_orch_so_addr = state.dev_orch_so_addr;
    reg_args.dev_orch_so_size = state.dev_orch_so_size;
    reg_args.residency_generation = state.residency_generation;
    const auto identity = callable_entry_identity(
        callable_id, state.residency_generation, state.signature, execution_mode_latch_.is_kernel()
    );
    reg_args.tensor_count = identity.tensor_count;
    reg_args.scalar_count = identity.scalar_count;
    snprintf(reg_args.device_orch_func_name, sizeof(reg_args.device_orch_func_name), "%s", state.func_name.c_str());
    snprintf(
        reg_args.device_orch_config_name, sizeof(reg_args.device_orch_config_name), "%s", state.config_name.c_str()
    );

    LOG_INFO("=== launch_aicpu_payload %s ===", host::KernelNames::RegisterCallableName);
    rc = launch_aicpu_payload(
        control_stream, &reg_args, sizeof(reg_args), host::KernelNames::RegisterCallableName, /*aicpu_num=*/1
    );
    if (rc != 0) {
        // Submission itself failed, so no AICPU task exists and nothing on the
        // device can be reading the uploaded orchestration SO. The caller may
        // release the registration.
        LOG_ERROR("register_callable_on_device: launch_aicpu_payload failed: %d", rc);
        return rc;
    }

    // Past this point the registration task is enqueued and the AICPU reads the
    // uploaded orchestration SO out of the callable's device buffer. A failed or
    // timed-out wait does not establish that it stopped, so admission is
    // poisoned rather than the buffer released: `accepts_dispatch()` turning
    // false is how the caller learns it must not unregister this callable.
    rc = aclrtSynchronizeStreamWithTimeout(control_stream, PLATFORM_STREAM_SYNC_TIMEOUT_MS);
    if (rc == ACL_ERROR_RT_STREAM_SYNC_TIMEOUT) {
        LOG_ERROR(
            "register_callable_on_device: stream sync timeout timeout_ms=%d device_id=%d — retaining callable "
            "ownership, the AICPU may still be reading its image",
            PLATFORM_STREAM_SYNC_TIMEOUT_MS, device_id_
        );
        kernel_exec_state_.poison(rc);
        return rc;
    }
    if (rc != 0) {
        LOG_ERROR(
            "register_callable_on_device: aclrtSynchronizeStreamWithTimeout failed: %d — retaining callable "
            "ownership, completion is not established",
            rc
        );
        ACL_LOG_ERROR_DETAIL(rc);
        kernel_exec_state_.poison(rc);
        return rc;
    }

    return commit_device_register(callable_id);
}

int DeviceRunnerBase::record_device_orch_callable(
    int32_t callable_id, uint64_t chip_buffer_hash, uint64_t aicore_image_hash, uint64_t chip_dev,
    const ChipCallable &callable, std::vector<ArgDirection> signature
) {
    // The AICPU executor reserves `orch_so_table_[MAX_REGISTERED_CALLABLE_IDS]`
    // (declared in src/common/task_interface/callable_protocol.h) and indexes
    // it by callable_id; rejecting an out-of-range id here keeps the host and
    // AICPU sides in sync and avoids an OOB access at run time.
    if (callable_id < 0 || callable_id >= MAX_REGISTERED_CALLABLE_IDS) {
        LOG_ERROR(
            "record_device_orch_callable: callable_id=%d out of range [0, %d)", callable_id, MAX_REGISTERED_CALLABLE_IDS
        );
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    const size_t orch_so_size = callable.binary_size();
    if (orch_so_size == 0) {
        LOG_ERROR("record_device_orch_callable: empty orch SO for callable_id=%d", callable_id);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (chip_buffer_hash == 0 || chip_dev == 0) {
        LOG_ERROR("record_device_orch_callable: missing chip buffer for callable_id=%d", callable_id);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (callables_.count(callable_id) != 0) {
        LOG_ERROR("record_device_orch_callable: callable_id=%d already registered", callable_id);
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    const uint64_t hash = simpler::common::utils::elf_build_id_64(callable.binary_data(), orch_so_size);

    if (next_callable_generation_ == 0) return PTO_RUNTIME_ERR_INVALID_STATE;
    CallableState state;
    state.residency_generation = next_callable_generation_++;
    state.hash = hash;
    state.chip_buffer_hash = chip_buffer_hash;
    state.aicore_image_hash = aicore_image_hash;
    state.dev_orch_so_addr = chip_dev + callable.binary_data_offset();
    state.dev_orch_so_size = orch_so_size;
    state.func_name = callable.func_name();
    state.config_name = callable.config_name();
    state.signature = std::move(signature);
    const bool inserted = callables_.emplace(callable_id, std::move(state)).second;
    if (!inserted) {
        LOG_ERROR("record_device_orch_callable: callable_id=%d was claimed concurrently", callable_id);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    LOG_TIMING(
        "Callable registration: device=%d runner=%p cid=%d chip_hash=0x%lx aicore_image_hash=0x%lx "
        "orch_hash=0x%lx orch_bytes=%zu",
        device_id_, static_cast<void *>(this), callable_id, chip_buffer_hash, aicore_image_hash, hash, orch_so_size
    );
    return 0;
}

int DeviceRunnerBase::record_host_orch_callable(
    int32_t callable_id, uint64_t chip_buffer_hash, uint64_t aicore_image_hash, void *host_dlopen_handle,
    void *host_orch_func_ptr, std::vector<ArgDirection> signature, bool calendar_pgo_disabled
) {
    if (callable_id < 0 || callable_id >= MAX_REGISTERED_CALLABLE_IDS) {
        LOG_ERROR(
            "record_host_orch_callable: callable_id=%d out of range [0, %d)", callable_id, MAX_REGISTERED_CALLABLE_IDS
        );
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (host_dlopen_handle == nullptr || host_orch_func_ptr == nullptr) {
        LOG_ERROR("record_host_orch_callable: null handle/fn for callable_id=%d", callable_id);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (chip_buffer_hash == 0) {
        LOG_ERROR("record_host_orch_callable: missing chip buffer for callable_id=%d", callable_id);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (callables_.count(callable_id) != 0) {
        LOG_ERROR("record_host_orch_callable: callable_id=%d already registered", callable_id);
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    CallableState state;
    state.chip_buffer_hash = chip_buffer_hash;
    state.aicore_image_hash = aicore_image_hash;
    state.host_dlopen_handle = host_dlopen_handle;
    state.host_orch_func_ptr = host_orch_func_ptr;
    state.calendar_pgo_disabled = calendar_pgo_disabled;
    state.signature = std::move(signature);
    const bool inserted = callables_.emplace(callable_id, std::move(state)).second;
    if (!inserted) {
        LOG_ERROR("record_host_orch_callable: callable_id=%d was claimed concurrently", callable_id);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    ++host_dlopen_total_;
    LOG_TIMING(
        "Callable registration: device=%d runner=%p cid=%d chip_hash=0x%lx aicore_image_hash=0x%lx "
        "host_dlopen_count=%zu",
        device_id_, static_cast<void *>(this), callable_id, chip_buffer_hash, aicore_image_hash, host_dlopen_total_
    );
    return 0;
}

int DeviceRunnerBase::unregister_callable(int32_t callable_id) {
    // Native reservation release is not a device-completion proof.
    if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
    const int context_rc = validate_current_context();
    if (context_rc != 0) return context_rc;
    auto it = callables_.find(callable_id);
    if (it == callables_.end()) {
        return 0;
    }
    if (it->second.use.use_count() > 1) return PTO_RUNTIME_ERR_INVALID_STATE;
    if (it->second.host_dlopen_handle != nullptr) {
        if (dlclose(it->second.host_dlopen_handle) != 0) return PTO_RUNTIME_ERR_INTERNAL;
        it->second.host_dlopen_handle = nullptr;
    }
    CallableState state = std::move(it->second);
    callables_.erase(it);
    aicpu_seen_callable_ids_.erase(callable_id);
    release_chip_callable_buffer(state.chip_buffer_hash);

    return 0;
}

bool DeviceRunnerBase::has_callable(int32_t callable_id) const { return callables_.count(callable_id) != 0; }

std::shared_ptr<void> DeviceRunnerBase::acquire_callable_host_state(
    int32_t callable_id, CallableHostStateKind kind, HostCallableStateFactory factory
) {
    const bool is_calendar_cache = kind == CallableHostStateKind::CalendarCache;
    if (is_calendar_cache && calendar_pgo_disabled_) return {};
    const std::lock_guard<std::mutex> lock(callable_registration_mu_);
    auto it = callables_.find(callable_id);
    if (it == callables_.end() || it->second.host_dlopen_handle == nullptr) return {};
    if (is_calendar_cache && it->second.calendar_pgo_disabled) return {};
    auto &state = is_calendar_cache ? it->second.calendar_cache : it->second.graph_config_structures;
    if (state == nullptr) state = factory();
    return state;
}

int DeviceRunnerBase::ensure_dma_workspace_provisioned() {
    if constexpr (std::string_view{SIMPLER_PLATFORM_NAME} == "a6") return 0;
    if (dma_workspace_handle_ != nullptr) {
        return dma_workspace_failed_ ? COMM_RECLAMATION_UNCONFIRMED : 0;
    }
    const uint32_t required_mask = dma_workspace_supported_mask();
    for (int kind = 0; kind < DMA_WORKSPACE_KIND_COUNT; ++kind)
        dma_workspace_addr_[kind] = 0;

    // The provisioned addresses are stable for the Worker's life.
    int rc =
        dma_workspace_provision(required_mask, dma_workspace_addr_, DMA_WORKSPACE_KIND_COUNT, &dma_workspace_handle_);
    if (rc == 0) {
        rc = dma_workspace_channel_count(dma_workspace_addr_[DMA_WORKSPACE_SDMA], &sdma_channel_count_);
    }
    const uint32_t lanes = static_cast<uint32_t>(max_block_dim_) * PLATFORM_AIV_CORES_PER_BLOCKDIM;
    if (rc == 0 && sdma_channel_count_ < lanes) {
        LOG_ERROR("SDMA workspace has %u channels for %u AIVs", sdma_channel_count_, lanes);
        rc = PTO_RUNTIME_ERR_UNSUPPORTED;
    }
    if (rc != 0) {
        LOG_ERROR("dma workspace: mask=0x%x failed: %d", required_mask, rc);
        for (int kind = 0; kind < DMA_WORKSPACE_KIND_COUNT; ++kind)
            dma_workspace_addr_[kind] = 0;
        dma_workspace_failed_ = dma_workspace_handle_ != nullptr;
        if (requires_device_reset(rc)) note_device_unusable(rc);
        return rc;
    }
    return 0;
}

int DeviceRunnerBase::ensure_dma_workspace_warmed() {
    if (dma_workspace_handle_ == nullptr || sdma_warmed_) {
        return 0;
    }
    // An unavailable warmup leaves init successful, because the only cost is
    // first-call latency. A device error does not: the card the warmup just
    // faulted on would otherwise reach the first run. No dma_workspace_release()
    // on that path — launch_sdma_warmup_kernel() has marked the runner unusable,
    // and per-resource release on a faulted card is exactly what finalize()'s
    // fatal path exists to avoid.
    const int rc = launch_sdma_warmup_kernel(sdma_warmup_binary_.data(), sdma_warmup_binary_.size());
    if (rc != 0) {
        LOG_ERROR("dma workspace: sdma warmup left the device unusable: %d", rc);
        return rc;
    }
    sdma_warmed_ = true;
    sdma_warmup_binary_.clear();
    sdma_warmup_binary_.shrink_to_fit();
    return 0;
}

int DeviceRunnerBase::launch_sdma_warmup_kernel(const void *binary, size_t size) {
    // Reaching here means the workspace was provisioned, so this platform does
    // support SDMA and a missing ELF is a build/staging regression rather than
    // the expected state — worth a warning even though it is not fatal.
    if (binary == nullptr || size == 0) {
        LOG_WARN("sdma warmup: no warmup ELF supplied; the first TPREFETCH_ASYNC will pay the cold control path");
        return 0;
    }
    const uint32_t channel_count = sdma_channel_count_;
    const uint64_t workspace = dma_workspace_addr_[DMA_WORKSPACE_SDMA];
    if (channel_count == 0 || workspace == 0) {
        LOG_INFO("sdma warmup: no channels or no workspace address; skipping");
        return 0;
    }

    if (sdma_warmup_bin_handle_ == nullptr) {
        rtDevBinary_t warmup_binary;
        std::memset(&warmup_binary, 0, sizeof(warmup_binary));
        // AIVEC, not the executor's ELF magic: this binary has no cube half.
        warmup_binary.magic = RT_DEV_BINARY_MAGIC_ELF_AIVEC;
        warmup_binary.version = 0;
        warmup_binary.data = binary;
        warmup_binary.length = size;
        int reg_rc = rtRegisterAllKernel(&warmup_binary, &sdma_warmup_bin_handle_);
        if (reg_rc != 0 || sdma_warmup_bin_handle_ == nullptr) {
            LOG_WARN("sdma warmup: rtRegisterAllKernel failed: %d; skipping warmup", reg_rc);
            sdma_warmup_bin_handle_ = nullptr;
            return 0;
        }
    }

    // One cache line per channel, see sdma_warmup_layout.h. Transient: the launch
    // is synchronized here, so nothing outlives this call.
    const size_t status_bytes = static_cast<size_t>(channel_count) * kSdmaWarmupStatusStrideBytes;
    void *status_dev = allocate_tensor(status_bytes);
    if (status_dev == nullptr) {
        LOG_WARN("sdma warmup: could not allocate %zu status bytes; skipping warmup", status_bytes);
        return 0;
    }
    // Zero means "no core reached this channel", so the buffer must start clean
    // for the readback below to be meaningful.
    int rc = device_memset(status_dev, 0, status_bytes);
    if (rc != 0) {
        LOG_WARN("sdma warmup: status zero-fill failed: %d; skipping warmup", rc);
        free_tensor(status_dev);
        return 0;
    }

    struct Args {
        uint64_t workspace;
        uint64_t status;
        uint64_t channel_count;
    };
    static_assert(std::is_trivially_copyable_v<Args> && std::is_standard_layout_v<Args>);
    Args args = {workspace, reinterpret_cast<uint64_t>(status_dev), channel_count};
    rtArgsEx_t rt_args;
    std::memset(&rt_args, 0, sizeof(rt_args));
    rt_args.args = &args;
    rt_args.argsSize = sizeof(args);

    rtTaskCfgInfo_t cfg = {};
    cfg.schemMode = RT_SCHEM_MODE_BATCH;

    // block_dim is kSdmaWarmupBlockDim, NOT channel_count: the cold cost is
    // per-channel and serializes in the engine regardless of how many cores push
    // on it, so extra blocks buy nothing (measured) and tying block_dim to the
    // channel count would break on any chip with fewer AIVs than channels. The
    // kernel walks channels grid-stride to cover all of them from 8 blocks.
    const auto started = std::chrono::steady_clock::now();
    rc = rtKernelLaunchWithHandleV2(
        sdma_warmup_bin_handle_, 0, kSdmaWarmupBlockDim, &rt_args, nullptr, stream_aicore_, &cfg
    );
    if (rc == 0) {
        rc = rtStreamSynchronize(stream_aicore_);
    }
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    if (rc != 0) {
        LOG_ERROR("sdma warmup: launch/sync failed: %d; the card is left poisoned", rc);
        // No free_tensor(status_dev): rtFree on a card that just failed an AICore
        // operation can block in DEV_RUNNING_DOWN. The allocation stays tracked by
        // mem_alloc_ and is forgotten wholesale by the fatal teardown the mark
        // below routes finalize() into.
        note_recover_device_or_mark_unusable(rc);
        return rc;
    }

    report_sdma_warmup_status(status_dev, channel_count, elapsed_ms);
    return 0;
}

void DeviceRunnerBase::report_sdma_warmup_status(void *status_dev, uint32_t channel_count, double elapsed_ms) {
    const size_t status_bytes = static_cast<size_t>(channel_count) * kSdmaWarmupStatusStrideBytes;
    std::vector<uint8_t> status_host(status_bytes, 0);
    const int rc = copy_from_device(status_host.data(), status_dev, status_bytes);
    free_tensor(status_dev);
    if (rc != 0) {
        LOG_WARN("sdma warmup: status D2H failed: %d; warmup ran but is unverified", rc);
        return;
    }

    uint32_t warmed = 0;
    uint32_t declined = 0;
    for (uint32_t channel = 0; channel < channel_count; ++channel) {
        uint32_t slot = 0;
        std::memcpy(
            &slot, status_host.data() + static_cast<size_t>(channel) * kSdmaWarmupStatusStrideBytes, sizeof(slot)
        );
        if (slot == kSdmaWarmupStatusOk) {
            ++warmed;
        } else if (slot == kSdmaWarmupStatusFailed) {
            ++declined;
        }
    }
    // TIMING, not INFO: this is a one-off multi-millisecond init cost paid to
    // remove the same cost from the first run, so it belongs with the other
    // performance markers that stay visible at the default threshold.
    if (warmed == channel_count) {
        LOG_TIMING("sdma warmup: %u/%u channels warmed in %.2f ms", warmed, channel_count, elapsed_ms);
    } else {
        // The two shortfalls have different causes: a declined channel was reached
        // but failed the warmup's preconditions (unpopulated SQ, non-empty queue),
        // while an unreached one means the walk itself did not cover the channel.
        LOG_WARN(
            "sdma warmup: only %u/%u channels warmed in %.2f ms (%u declined, %u unreached); "
            "the rest keep their cold-start cost",
            warmed, channel_count, elapsed_ms, declined, channel_count - warmed - declined
        );
    }
}

uint64_t DeviceRunnerBase::callable_hash(int32_t callable_id) const {
    auto it = callables_.find(callable_id);
    return it == callables_.end() ? 0 : it->second.hash;
}

// Each runtime supplies its own Host binding in runtime_maker.cpp.
extern "C" int bind_callable_to_runtime_impl(
    Runtime *runtime, const HostApi *api, const ChipStorageTaskArgs *orch_args, void *host_orch_func_ptr,
    const WorkerLayout *layout
);

int DeviceRunnerBase::validate_caller_submission_args(int32_t callable_id, const void *args) const {
    if (args == nullptr) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    const auto found = callables_.find(callable_id);
    if (found == callables_.end()) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    const auto &call = *static_cast<const ChipStorageTaskArgs *>(args);
    if (call.tensor_count() < 0 || call.tensor_count() > CHIP_MAX_TENSOR_ARGS ||
        static_cast<size_t>(call.tensor_count()) > found->second.signature.size())
        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    for (int i = 0; i < call.tensor_count(); ++i) {
        const auto &tensor = call.tensor(i);
        if (tensor.address_space == AddressSpace::HOST && tensor.transfer == TensorTransfer::NONE &&
            tensor.direction() != ArgDirection::IN) {
            return PTO_RUNTIME_ERR_UNSUPPORTED;
        }
    }
    return 0;
}

template <class RuntimeType, class Tables>
static void bind_runtime_callable_tables(RuntimeType &runtime, const Tables &tables) {
    const auto *objects = tables.object_table.empty() ? nullptr : tables.object_table.data();
    if constexpr (RuntimeType::USES_DEVICE_CALLABLE_TABLE) {
        runtime.set_callable_tables(objects, tables.object_table_dev, 0, tables.table_len);
    } else {
        runtime.set_host_callable_table(objects, tables.table_len, tables.dump_signatures.data());
        bind_registered_input_cache_proofs(runtime, tables.input_cache_proofs);
    }
}

int DeviceRunnerBase::bind_callable_to_runtime(
    Runtime &runtime, int32_t callable_id, const HostApi *api, const void *orch_args
) {
    // Clear before anything else, including before the registry lookup: an id
    // that is gone is exactly the case where the reference still standing names
    // a block `unregister_callable` already freed, and the scheduler
    // dereferences these addresses for the AICore to call what it finds there.
    // So no bind — refused, failed, or successful — may leave a predecessor's.
    runtime.clear_callable_tables();
    auto it = callables_.find(callable_id);
    if (it == callables_.end()) {
        LOG_ERROR("bind_callable_to_runtime: callable_id=%d not registered", callable_id);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    const auto &state = it->second;
    const auto *args = static_cast<const PlatformChipArgs *>(orch_args);
    if (const int rc = validate_entry_directions(args, state.signature); rc != 0) return rc;

    auto block = chip_callable_buffers_.find(state.chip_buffer_hash);
    if (block == chip_callable_buffers_.end() || block->second.release_pending) {
        LOG_ERROR("bind_callable_to_runtime: callable_id=%d has no retained registration block", callable_id);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    // The tables were built and copied by the registration that retained this
    // block, and the content hash keying it covers the child func_ids and
    // offsets they are derived from, so every callable_id sharing the block
    // binds the same complete view. A callable with no children publishes no
    // table and every lookup against it reads 0.
    const ChipCallableBuffer &tables = block->second;
    // Tell the AICPU which orch_so_table_ slot this run dispatches. The orch SO
    // descriptor itself was delivered at register time via RegisterCallableArgs.
    runtime.set_active_callable_id(callable_id, state.chip_buffer_hash);
    bind_runtime_callable_tables(runtime, tables);

    return bind_callable_to_runtime_impl(&runtime, api, args, state.host_orch_func_ptr, worker_layout_.get());
}

void DeviceRunnerBase::apply_call_config(const CallConfig &config) {
    set_chip_swimlane_enabled(config.enable_chip_swimlane);
    set_pmu_enabled(config.enable_pmu > 0);
    set_output_prefix(config.output_prefix);
}

void DeviceRunnerBase::begin_host_phase_run(uint32_t pipeline_slot, const DfxRunConfig &dfx) {
    if (pipeline_slot >= host_phase_runs_.size()) return;
    if (get_prepare_plan(pipeline_slot)) return;
    host_phase_runs_[pipeline_slot].begin(dfx);
}

HostPhaseRecordPool *
DeviceRunnerBase::host_phase_pool_arm(uint32_t pipeline_slot, bool producer_wants_records) noexcept {
    if (pipeline_slot >= host_phase_runs_.size()) return nullptr;
    HostPhaseRunState &run = host_phase_runs_[pipeline_slot];
    // Only a host-orchestrating bind reaches this, so arriving here is what
    // makes the run's orchestrator phases host-produced.
    run.host_orchestrated = run.chip_swimlane_level == ChipSwimlaneLevel::ORCH_PHASES;

    // arm() allocates the pool's buffers, so it can throw; this path is noexcept,
    // where an escaping exception is std::terminate. A pass that cannot get its
    // storage collects no records and says so by handing back nullptr.
    HostPhaseRecordPool *pool = nullptr;
    try {
        pool = get_prepare_plan(pipeline_slot) ? run.records.resume() :
                                                 run.records.arm(run.wants_records(producer_wants_records));
    } catch (...) {
        LOG_WARN("Host phase pool could not be armed; this pass collects no per-event records");
    }
    if (!run.host_orchestrated) return pool;

    return pool;
}

void DeviceRunnerBase::publish_host_phase_run_to_collector(uint32_t pipeline_slot) noexcept {
    if (pipeline_slot >= host_phase_runs_.size()) return;
    const HostPhaseRunState &run = host_phase_runs_[pipeline_slot];
    // Read by the collector's initialize() when it sizes the orch phase pool, so
    // this has to precede it — both now run from the launch arming.
    chip_swimlane_collector_.set_host_orchestrated(run.host_orchestrated);
}

void DeviceRunnerBase::publish_host_phase_records_to_swimlane(uint32_t pipeline_slot, uint64_t recording_key) {
    if (pipeline_slot >= host_phase_runs_.size()) return;
    const simpler::dfx::HostPhaseRecordStore &records = host_phase_runs_[pipeline_slot].records;
    if (records.finished()) chip_swimlane_collector_.set_host_phase_records_for_run(recording_key, records);
}

// =============================================================================
// Group E (minimal) — shared AICPU launch helper
// =============================================================================

int DeviceRunnerBase::launch_aicpu_payload(
    rtStream_t stream, void *args, size_t args_size, const char *kernel_name, int aicpu_num,
    const std::vector<rtHostInputInfo_t> &relocations
) {
    // For the run entry, kernel_name is host::KernelNames::RunName — the runtime
    // SO's actual exported symbol (simpler_aicpu_exec). LaunchBuiltInOp
    // dispatches via rtsLaunchCpuKernel on the cached rtFuncHandle resolved by
    // LoadAicpuOp::Init at first-time bootstrap.
    return load_aicpu_op_.LaunchBuiltInOp(stream, args, args_size, aicpu_num, kernel_name, relocations);
}

int DeviceRunnerBase::finalize_common() {
    if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
    // The arch has attached the closing thread. Propagate failures through
    // its normal retry or fatal-reset policy before sweeping the allocator.
    const int rc = calendar_samples_.close();
    if (rc != 0) {
        if (requires_device_reset(rc)) {
            close_fatal_rc_ = rc;
            note_device_unusable(rc);
        }
        return rc;
    }
    if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
    return finalize_common_impl(false);
}

int DeviceRunnerBase::abandon_common_after_device_failure() { return finalize_common_impl(true); }

int DeviceRunnerBase::finalize_common_impl(bool abandon_device_resources) {
    if (!abandon_device_resources && !can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
    close_fatal_rc_ = 0;
    const bool managed_a5 = kA5CallerMemory && workspace_.enabled();
    simpler::DeviceReleaseOutcome close_outcome;
    auto capture = [&close_outcome](int err) {
        (void)close_outcome.record(err);
    };
    auto close_return = [&]() -> int {
        if (close_outcome.has_reset()) close_fatal_rc_ = close_outcome.reset_error;
        const int out = managed_a5 ? close_outcome.first_or_reset() : close_outcome.error_or_reset();
        return out != 0 ? out : PTO_RUNTIME_ERR_INVALID_STATE;
    };
    auto capture_or_reset = [&](int err) -> bool {
        if (err != 0) (void)close_outcome.record(err);
        if (close_outcome.has_reset()) {
            close_fatal_rc_ = close_outcome.reset_error;
            note_device_unusable(close_outcome.reset_error);
            return true;
        }
        return !abandon_device_resources && !can_accept_run();
    };
    if (abandon_device_resources) {
        std::lock_guard<std::mutex> lock(execution_gates_mu_);
        if (!execution_gates_.empty() && !terminal_reset_confirmed()) return PTO_RUNTIME_ERR_INVALID_STATE;
        for (auto it = execution_gates_.begin(); it != execution_gates_.end();) {
            const int rc = (*it)->abandon_after_device_reset();
            if (rc != 0) return rc;
            it = execution_gates_.erase(it);
        }
    }
    if (!abandon_device_resources) {
        std::lock_guard<std::mutex> lock(execution_gates_mu_);
        if (!execution_gates_.empty()) return PTO_RUNTIME_ERR_INVALID_STATE;
    }
    if (abandon_device_resources) {
        if (!prepared_resources_can_abandon()) return PTO_RUNTIME_ERR_INVALID_STATE;
        std::lock_guard<std::mutex> storage_lock(prepared_storage_mutex_);
        prepared_uses_.clear();
    } else if (prepared_storage_in_use()) {
        return PTO_RUNTIME_ERR_INVALID_STATE;
    }
    // A failed bind may still hold its selected generation before publication.
    // Leave live pinned host generations in place inside scheduler_state_storage_
    // on the healthy path so teardown never grows retired_pinned_host_storage_.
    {
        std::lock_guard<std::mutex> storage_lock(prepared_storage_mutex_);
        if (program_input_pool_) {
            if (!abandon_device_resources) {
                if (program_input_pool_.use_count() != 1) return PTO_RUNTIME_ERR_INVALID_STATE;
                if (!can_accept_run()) return close_return();
                if (const int rc = unregister_program_pool_(program_input_pool_.get()); rc != 0) {
                    if (capture_or_reset(rc)) return close_return();
                    return rc;
                }
            }
            program_input_pool_.reset();
            program_input_pool_bytes_ = 0;
            unregister_program_pool_ = nullptr;
            if (!abandon_device_resources && !can_accept_run()) return close_return();
        }
        // Late destruction of a host lease must never call RTS on a closed context.
        for (auto &storage : program_input_storage_) {
            if (!storage) continue;
            if (abandon_device_resources) {
                storage->abandon_pinned();
            } else {
                if (!can_accept_run()) return close_return();
                if (const int rc = storage->release_pinned(rtFreeHost); rc != 0) {
                    if (capture_or_reset(rc)) return close_return();
                    return rc;
                }
                if (!can_accept_run()) return close_return();
            }
        }
        program_input_storage_.clear();
        for (auto &bind : scheduler_state_storage_) {
            bind.execution.device.reset();
            bind.profiling.device.reset();
            if (abandon_device_resources) {
                if (bind.execution.host) bind.execution.host->abandon_pinned();
                if (bind.profiling.host) bind.profiling.host->abandon_pinned();
                bind.execution.host.reset();
                bind.profiling.host.reset();
            } else {
                if (bind.execution.host && !bind.execution.host->is_pinned()) bind.execution.host.reset();
                if (bind.profiling.host && !bind.profiling.host->is_pinned()) bind.profiling.host.reset();
            }
        }
        for (auto &staging : host_transfer_staging_) {
            if (abandon_device_resources) {
                if (staging.storage) staging.storage->abandon_pinned();
                staging.storage.reset();
                if (staging.checked_out) staging.checked_out->store(false, std::memory_order_release);
            } else if ((!staging.checked_out || !staging.checked_out->load(std::memory_order_acquire)) &&
                       staging.storage && !staging.storage->is_pinned()) {
                staging.storage.reset();
            }
        }
        if (abandon_device_resources) {
            for (auto &entry : retired_pinned_host_storage_)
                entry->abandon_pinned();
            retired_pinned_host_storage_.clear();
        }
    }
    if (abandon_device_resources) {
        for (auto &bank : retired_prepared_regions_)
            bank.abandon_after_device_failure();
        retired_prepared_regions_.clear();
        for (auto &storage : retired_temporary_storage_)
            storage->abandon();
        retired_temporary_storage_.clear();
        for (auto &storage : retired_submission_storage_)
            release_submission_storage(*storage, true);
        retired_submission_storage_.clear();
    } else {
        const int retired_rc = reclaim_prepared_storage(&close_outcome);
        if (retired_rc != 0) {
            (void)capture_or_reset(retired_rc);
            return close_return();
        }
        if (!can_accept_run()) return close_return();
    }
    // A partially initialized spare may still have work on the control stream.
    while (!spare_submission_storage_.empty()) {
        simpler::DeviceReleaseOutcome spare_outcome;
        const int rc = release_submission_storage(
            *spare_submission_storage_.back(), abandon_device_resources,
            abandon_device_resources ? nullptr : &spare_outcome
        );
        if (!abandon_device_resources) {
            (void)close_outcome.merge(spare_outcome);
            if (capture_or_reset(rc)) return close_return();
            if (rc != 0) return close_return();
            if (!can_accept_run()) return close_return();
        } else if (rc != 0) {
            return rc;
        }
        spare_submission_storage_.pop_back();
    }
    if (!abandon_device_resources && execution_mode_latch().is_kernel()) {
        const int rc = kernel_exec_state_.begin_close();
        if (rc != 0) {
            if (capture_or_reset(rc)) return close_return();
            return rc;
        }
        if (!can_accept_run()) return close_return();
    }
    const int arch_rc = release_arch_context_resources_with_outcome(
        abandon_device_resources, abandon_device_resources ? nullptr : &close_outcome
    );
    if (arch_rc != 0) {
        if (!abandon_device_resources && capture_or_reset(arch_rc)) return close_return();
        return arch_rc;
    }
    if (!abandon_device_resources && !can_accept_run()) return close_return();

    dfx_execution_.forget_transport();
    if (dfx_execution_gm_ != nullptr) {
        const int dfx_rc = abandon_device_resources ? 0 : mem_alloc_.free(dfx_execution_gm_);
        if (dfx_rc != 0) {
            if (capture_or_reset(dfx_rc)) return close_return();
            return dfx_rc;
        }
        dfx_execution_gm_ = nullptr;
        if (!abandon_device_resources && !can_accept_run()) return close_return();
    }
    if (const int err = release_frequency_ring(abandon_device_resources); err != 0) {
        if (!abandon_device_resources && capture_or_reset(err)) return close_return();
        return err;
    }
    if (!abandon_device_resources && !can_accept_run()) return close_return();

    // Teardown invariant: finalize_common() is the single place that releases
    // every RTS/device-owning resource, and the subclass runs it BEFORE its
    // device reset / aclFinalize. Several base-class members have destructors
    // that themselves call an RTS API -- LoadAicpuOp::~ -> rtsBinaryUnload,
    // MemoryAllocator::~ -> finalize -> rtFree, DeviceArena::~ -> release ->
    // rtFree. A member destructor runs (per C++ rules) only AFTER finalize()
    // returns, i.e. AFTER aclFinalize has torn down the RTS context, and
    // touching an RTS interface on a dead context segfaults on a5 (a2a3 happens
    // to tolerate it). So each such member is released explicitly here while RTS
    // is live; every release is idempotent (guarded on a handle / committed_ /
    // raw_base_ flag) so the eventual destructor no-ops. Any new member owning
    // an RTS/device resource must be released here, with an idempotent
    // destructor as the backstop. See issue #1197.
    // Streams are persistent for the DeviceRunner's lifetime; destroy them here.
    // Intentionally no pre-destroy sync: when a run hits the AICore op-timeout
    // chain (PR #718), the AICPU stream surfaces ACL_ERROR_RT_AICPU_EXCEPTION
    // (507018) at run-path sync; calling aclrtSynchronizeStream* again on the
    // error-state stream at finalize wedges subsequent tests (observed: 507018
    // / 507899 / 507901 cascade across the whole st-onboard-a2a3 suite).
    // rtStreamDestroy on an error-state stream is the supported teardown path.
    if (abandon_device_resources) {
        LOG_WARN("Fatal teardown: force reset/quarantine finished; skipping per-resource RTS destroy/free calls");
    }
    // Anything this device reported and nobody has read yet is reported now:
    // after this the runner stops looking, and a notification that arrived
    // during teardown is the one most worth having in the log. Observation only
    // — the admission this could refuse is already over, and the consumer itself
    // starts no drain, reset or recovery, which this path could not survive.
    (void)consume_device_fault_notices();
    release_device_fault_monitor();
    // Completion-boundary events are released ahead of the streams they were
    // recorded on: no run is left to wait on them here, and a destroyed stream
    // cannot be the thing that proves a surviving event safe to drop.
    auto stopped = [](void *ctx) -> bool {
        return !static_cast<DeviceRunnerBase *>(ctx)->can_accept_run();
    };
    for (auto &storage : submission_storage_) {
        auto &fence = storage->fence;
        if (abandon_device_resources) {
            fence->abandon();
        } else if (capture_or_reset(fence->release(&close_outcome, stopped, this))) {
            return close_return();
        }
    }
    for (auto &storage : submission_storage_) {
        auto &order = storage->caller_order;
        if (abandon_device_resources) {
            order->abandon();
        } else if (capture_or_reset(order->release(&close_outcome, stopped, this))) {
            return close_return();
        }
    }
    // After the fences, in both directions. An abandoned fence is what lets its
    // tokens be dropped at all; a released one refused while any was live, so
    // reaching here with an undischarged wait means the release above already
    // reported it and the proof events stay named rather than destroyed.
    if (abandon_device_resources) {
        capture(queued_waits_->abandon());
    } else if (capture_or_reset(queued_waits_->release_events(&close_outcome, stopped, this))) {
        return close_return();
    }
    // The control stream and callable source allocations remain live until
    // device-side cleanup acknowledges completion AND RTS unload succeeds.
    // Native finalization has already refused outstanding eager runs.
    if (!abandon_device_resources) {
        if (close_outcome.first_or_reset() != 0) return close_return();
        rtStream_t control_stream = static_cast<rtStream_t>(kernel_exec_state_.hidden_stream(KernelStreamKind::Aicpu));
        if (control_stream == nullptr) control_stream = stream_aicpu_;
        const int loader_rc = load_aicpu_op_.Finalize(control_stream);
        if (loader_rc != 0) {
            if (capture_or_reset(loader_rc)) return close_return();
            return loader_rc;
        }
        // HBG's orchestration images are host-owned. Preserve any failed
        // handle and the remaining source/control owners for explicit retry.
        for (auto &item : callables_) {
            void *&handle = item.second.host_dlopen_handle;
            if (handle == nullptr) continue;
            if (dlclose(handle) != 0) return PTO_RUNTIME_ERR_INTERNAL;
            handle = nullptr;
        }
        if (aicpu_initialized_ && control_stream != nullptr) {
            trace_clock_samples(control_stream, device_id_, /*phase=*/1);
        }
        if (!can_accept_run()) return close_return();
    }
    auto close_persistent_stream = [&](rtStream_t &stream) -> bool {
        if (stream == nullptr) return true;
        if (abandon_device_resources) {
            stream = nullptr;
            return true;
        }
        const int destroy_rc = static_cast<int>(rtStreamDestroy(stream));
        if (destroy_rc == 0) {
            stream = nullptr;
            return can_accept_run();
        }
        // Retain the handle on failure so ordinary close retries can destroy
        // it and fatal teardown clears it via abandon without leaking it.
        return !capture_or_reset(destroy_rc) && can_accept_run();
    };
    if (!close_persistent_stream(retired_bootstrap_stream_)) return close_return();
    if (!close_persistent_stream(stream_aicpu_)) return close_return();
    if (!close_persistent_stream(stream_aicore_)) return close_return();

    // Release the async-DMA provider (SDMA STARS streams + workspace) only on
    // healthy teardown. A fatal reset invalidates its device resources as a
    // group, so running its per-stream destructor afterwards is unsafe.
    if (dma_workspace_handle_ != nullptr) {
        if (abandon_device_resources) {
            dma_workspace_abandon_after_reset(dma_workspace_handle_);
        } else {
            const int release_rc = dma_workspace_release(dma_workspace_handle_);
            if (release_rc != 0) {
                dma_workspace_failed_ = true;
                (void)capture_or_reset(release_rc);
                return close_return();
            }
        }
        dma_workspace_handle_ = nullptr;
        dma_workspace_failed_ = false;
        if (!abandon_device_resources && !can_accept_run()) return close_return();
    }
    for (int kind = 0; kind < DMA_WORKSPACE_KIND_COUNT; ++kind)
        dma_workspace_addr_[kind] = 0;

    bool kernel_cleanup_failed = false;

    if (abandon_device_resources) {
        load_aicpu_op_.ForgetWithoutUnload();
        mem_alloc_.abandon_after_device_failure();
    }

    // aicore_bin_handle_ was registered once via rtRegisterAllKernel; CANN
    // releases its device-side state when the device context tears down. Same for
    // the SDMA warmup ELF's separate handle.
    aicore_bin_handle_ = nullptr;
    sdma_warmup_bin_handle_ = nullptr;
    sdma_channel_count_ = 0;
    sdma_warmed_ = false;
    aicpu_runtime_registered_ = false;
    // RTS registration is retired above; CANN may retain the immutable SO.
    // Clear the one-shot guard so a reused runner re-launches
    // simpler_aicpu_init on the next ensure_aicpu_initialized().
    aicpu_initialized_ = false;

    // Release any chip callable buffers callers forgot to unregister. On a
    // kernel context a failed free keeps its entry so an explicit close can
    // retry it; dropping it here would make MemoryAllocator::finalize() clear
    // the last ownership record and turn the retry into a false success. A
    // A program context erases regardless: it resets its device below, and an
    // entry that outlived that reset would answer the next generation's dedup
    // lookup with an address from the one that just ended.
    if (!abandon_device_resources) {
        for (auto it = chip_callable_buffers_.begin(); it != chip_callable_buffers_.end();) {
            if (!can_accept_run()) return close_return();
            const int free_rc = mem_alloc_.free(it->second.allocation_ptr());
            if (free_rc != 0) {
                if (capture_or_reset(free_rc)) return close_return();
                if (retains_failed_callable_release()) {
                    kernel_cleanup_failed = true;
                    ++it;
                    continue;
                }
                LOG_ERROR(
                    "finalize: free of chip_dev=0x%lx failed: %d — clearing callable bookkeeping before device reset",
                    it->second.chip_dev, free_rc
                );
                it = chip_callable_buffers_.erase(it);
                continue;
            }
            LOG_TIMING(
                "Callable image freed: device=%d runner=%p chip_hash=0x%lx chip_dev=0x%lx alloc_bytes=%zu", device_id_,
                static_cast<void *>(this), it->first, it->second.chip_dev, it->second.total_size
            );
            it = chip_callable_buffers_.erase(it);
            if (capture_or_reset(0)) return close_return();
        }
    } else {
        LOG_TIMING(
            "Callable images abandoned: device=%d runner=%p count=%zu", device_id_, static_cast<void *>(this),
            chip_callable_buffers_.size()
        );
        chip_callable_buffers_.clear();
    }

    if (abandon_device_resources) {
        // Host orchestration handles are independent of the retired device.
        for (auto &item : callables_) {
            if (item.second.host_dlopen_handle != nullptr) (void)dlclose(item.second.host_dlopen_handle);
        }
    }
    callables_.clear();
    aicpu_seen_callable_ids_.clear();
    aicpu_dlopen_total_ = 0;

    // Release the three per-Worker pooled arenas (GM heap, shared memory, optional
    // trb runtime arena — each its own device_malloc). Must precede
    // mem_alloc_.finalize() so the arenas free through the still-live
    // allocator, not after it.
    for (auto &bank : arena_banks_) {
        if (abandon_device_resources) {
            bank->gm_heap->arena.abandon_after_device_failure();
            bank->gm_sm->arena.abandon_after_device_failure();
            bank->runtime_pool->arena.abandon_after_device_failure();
        } else {
            if (capture_or_reset(bank->gm_heap->arena.release())) return close_return();
            if (capture_or_reset(bank->gm_sm->arena.release())) return close_return();
            if (capture_or_reset(bank->runtime_pool->arena.release())) return close_return();
        }
    }
    if (heap_pool_) {
        if (abandon_device_resources) {
            heap_pool_->abandon();
        } else {
            simpler::DeviceReleaseOutcome heap_outcome;
            heap_pool_->reset(&heap_outcome, stopped, this);
            (void)close_outcome.merge(heap_outcome);
            if (capture_or_reset(0)) return close_return();
        }
    }
    {
        std::lock_guard<std::mutex> lock(heap_lease_mutex_);
        heap_leases_.clear();
    }

    if (abandon_device_resources) {
        abandon_scheduler_state_storage();
        for (auto &storage : temporary_storage_)
            storage->abandon();
        // Forget the mappings without unregistering: the reset invalidated them
        // and the call would be a further device operation.
        (void)child_memory_host_views_.take_all();
    } else {
        simpler::DeviceReleaseOutcome sched_outcome;
        const int sched_rc = release_scheduler_state_storage(&sched_outcome);
        (void)close_outcome.merge(sched_outcome);
        if (capture_or_reset(sched_rc)) return close_return();
        simpler::DeviceReleaseOutcome temp_outcome;
        const int temp_rc = clear_temporary_buffer(&temp_outcome);
        (void)close_outcome.merge(temp_outcome);
        if (capture_or_reset(temp_rc)) return close_return();
    }
    // Pure host memory, so all three are returned on either path — a force reset
    // invalidated device allocations, not these pages.
    release_sm_mirrors();
    release_run_image_stagings();
    release_graph_staging();

    // Host observations retire independently of the retained device targets.
    // Their backing is released with submission storage below.
    device_timing_armed_.fill(false);
    if (abandon_device_resources) {
        std::lock_guard<std::mutex> lock(run_result_mu_);
        for (const auto &result : outstanding_results_)
            result->lease.abandon_after_reset();
        outstanding_results_.clear();
        reported_pool_.abandon();
    } else {
        simpler::DeviceReleaseOutcome results_outcome;
        const int results_rc = finalize_device_run_results(&results_outcome);
        (void)close_outcome.merge(results_outcome);
        if (capture_or_reset(results_rc)) return close_return();
    }

    // The AICore register-address tables are device constants committed once per
    // device context, so this is where they are returned — same window and same
    // ordering constraint as the device-wall buffers above. Release keys on the
    // address, not the committed flag: a table whose host-to-device copy failed
    // is still owned and still has to be freed. Both fields are cleared on both
    // paths, so a re-provisioned runner commits again for its new device
    // generation, and on the fatal path the allocator has already forgotten the
    // block. An address whose free fails is retained for a later retry, matching
    // the slot blocks below.
    auto release_reg_table = [&](uint64_t &table, bool &committed) -> int {
        if (table == 0) {
            committed = false;
            return 0;
        }
        int free_rc = 0;
        if (abandon_device_resources) {
            table = 0;
        } else {
            free_rc = mem_alloc_.free(reinterpret_cast<void *>(table));
            if (free_rc == 0) {
                table = 0;
            } else if (!requires_device_reset(free_rc)) {
                capture(PTO_RUNTIME_ERR_INTERNAL);
                free_rc = 0;
            }
        }
        committed = false;
        return free_rc;
    };
    if (capture_or_reset(release_reg_table(aicore_ctrl_reg_table_dev_, aicore_ctrl_reg_table_committed_)))
        return close_return();
    if (capture_or_reset(release_reg_table(aicore_pmu_reg_table_dev_, aicore_pmu_reg_table_committed_)))
        return close_return();

    // Each slot's KernelArgs / runtime blocks outlive the runs that
    // use them, so this is where they are returned — same reason and same
    // ordering constraint as the device-wall buffer above. A failing free keeps
    // its block recorded, so reporting the error is what lets a caller retry
    // reach it.
    for (auto &storage : submission_storage_) {
        simpler::DeviceReleaseOutcome slot_outcome;
        const int storage_rc = release_submission_storage(*storage, abandon_device_resources, &slot_outcome);
        if (!abandon_device_resources) {
            (void)close_outcome.merge(slot_outcome);
            if (capture_or_reset(storage_rc)) return close_return();
        } else {
            capture(storage_rc);
        }
        kernel_cleanup_failed = kernel_cleanup_failed || (execution_mode_latch().is_kernel() && storage_rc != 0);
    }
    // Reclaim any pinned host staging whose last owner lived in unpublished slot metadata.
    if (!abandon_device_resources) {
        if (capture_or_reset(reclaim_prepared_storage(&close_outcome))) return close_return();
        if (!can_accept_run()) return close_return();
        std::lock_guard<std::mutex> storage_lock(prepared_storage_mutex_);
        simpler::DeviceReleaseOutcome pinned_outcome;
        const int pinned_rc = reclaim_pinned_host_storage_locked(/*include_active_slots=*/true, &pinned_outcome);
        (void)close_outcome.merge(pinned_outcome);
        if (capture_or_reset(pinned_rc)) return close_return();
        bool has_live_pinned_host = !retired_pinned_host_storage_.empty();
        for (const auto &bind : scheduler_state_storage_) {
            if ((bind.execution.host && bind.execution.host->is_pinned()) ||
                (bind.profiling.host && bind.profiling.host->is_pinned())) {
                has_live_pinned_host = true;
                break;
            }
        }
        if (!has_live_pinned_host) {
            for (const auto &staging : host_transfer_staging_) {
                if ((staging.storage && staging.storage->is_pinned()) ||
                    (staging.checked_out && staging.checked_out->load(std::memory_order_acquire))) {
                    has_live_pinned_host = true;
                    break;
                }
            }
        }
        if (has_live_pinned_host) capture(PTO_RUNTIME_ERR_INVALID_STATE);
    }
    // Keep failed device frees reachable for retry; allocator-wide teardown
    // must not bypass these owners.
    if (close_outcome.first_or_reset() != 0 && !abandon_device_resources) return close_return();

    if (!abandon_device_resources) {
        const int close_rc = kernel_exec_state_.close();
        if (requires_device_reset(close_rc)) {
            const int first_teardown_rc = kernel_exec_state_.unexpected_teardown_error();
            if (first_teardown_rc != 0 && !requires_device_reset(first_teardown_rc)) capture(first_teardown_rc);
        }
        if (capture_or_reset(close_rc)) return close_return();
        kernel_cleanup_failed = kernel_cleanup_failed || (execution_mode_latch().is_kernel() && close_rc != 0);
    }

    // Free all remaining allocations (including handshake buffer and binGmAddr)
    if (!abandon_device_resources) {
        // A failed persistent release keeps its address for explicit close
        // retry. MemoryAllocator::finalize() retires runtime-owned records even
        // when rtFree fails, which would turn that retry into a false
        // success. Preserve the allocator and all remaining runner state until
        // the kernel cleanup has completed.
        if (kernel_cleanup_failed) return close_return();
        // If admission became poisoned before or during close, stop immediately
        // without unmapping host views or running allocator/workspace sweeps.
        if (!can_accept_run()) return close_return();
        // The mappings name the allocations mem_alloc_ is about to free, so
        // they cannot be released after it. A force reset already invalidated
        // both, and the unregister would be a further device call.
        if (!workspace_.enabled()) {
            // Unmanaged: retire tracked caller storage before the runtime-owned sweep.
            if (capture_or_reset(release_child_memory_host_views(&close_outcome)) || !can_accept_run()) {
                return close_return();
            }
            const int sweep_rc = mem_alloc_.finalize_except(
                [](void *, std::size_t, void *ctx) {
                    return static_cast<DeviceRunnerBase *>(ctx)->can_accept_run() ?
                               MemoryAllocator::SweepAction::FreeIt :
                               MemoryAllocator::SweepAction::KeepIt;
                },
                nullptr, this
            );
            if (capture_or_reset(sweep_rc)) return close_return();
        } else {
            // The last drain point, for a context that submitted no further
            // run after its obsolete generations became reclaimable. Close
            // runs on the owner thread with the device still up, so the
            // releases are legal here; anything this cannot prove safe falls
            // through to the two steps below.
            WorkspaceCloseErrors errors;
            workspace_close_errors_ = &errors;
            RAIIScopeGuard end_workspace_close([&] {
                workspace_close_errors_ = nullptr;
            });
            auto stop_after_release = [&](int step_rc) {
                if (errors.first != 0) capture(errors.first);
                if (step_rc != 0) capture(step_rc);
                if (errors.fatal != 0) capture(errors.fatal);
                const int fault = errors.fatal != 0 ? errors.fatal :
                                                      (close_outcome.has_reset() ? close_outcome.reset_error : step_rc);
                if (!requires_device_reset(fault)) return false;
                close_fatal_rc_ = fault;
                note_device_unusable(fault);
                return true;
            };
            if (stop_after_release(reclaim_workspace_obsolete()) || !can_accept_run()) return close_return();
            // Mappings first, exactly as the unmanaged path does: the releases
            // below hand allocations back to the platform, and a host mapping
            // over one of them would outlive its pages. The ledger keeps the
            // block of any mapping that could not be dropped, and the managed
            // release path unmaps each block it frees, so no ordering here can
            // leave a freed range mapped.
            if (capture_or_reset(release_child_memory_host_views(&close_outcome)) || !can_accept_run()) {
                return close_return();
            }
            // Every block no consumer references goes back the ordinary way
            // first, so the sweep below is left with what could not be proven
            // unused.
            if (stop_after_release(workspace_.release_unreferenced(&close_outcome)) || !can_accept_run()) {
                return close_return();
            }
            // The sweep holds the ledger's lock for its whole duration, taken
            // before the allocator's — the order every other path uses. Its
            // callbacks work through a view that assumes that lock is held, so
            // they allocate nothing and cannot throw. A failed caller release
            // retains that allocation and stops the terminal sweep.
            //
            // Scoped, because the proof below reads the report, which takes the
            // same mutex: the sweep has to be destroyed and its lock released
            // before that call, not merely finished.
            int sweep_rc = 0;
            {
                struct Sweep {
                    WorkspaceManager::TerminalSweep ledger;
                    WorkspaceCloseErrors &errors;
                    DeviceRunnerBase &runner;
                } sweep{workspace_.begin_terminal_sweep(), errors, *this};
                sweep_rc = mem_alloc_.finalize_except(
                    [](void *base, std::size_t /*bytes*/, void *ctx) {
                        auto &state = *static_cast<Sweep *>(ctx);
                        // A fatal retry or concurrent poison leaves remaining storage quarantined until owner reset.
                        return state.errors.fatal != 0 || !state.runner.can_accept_run() ||
                                       state.ledger.must_keep(base) ?
                                   MemoryAllocator::SweepAction::KeepIt :
                                   MemoryAllocator::SweepAction::FreeIt;
                    },
                    [](void *base, int rc, MemoryAllocator::SweepAction acted, void *ctx) {
                        auto &state = *static_cast<Sweep *>(ctx);
                        state.ledger.note_result(base, rc, acted == MemoryAllocator::SweepAction::KeepIt);
                        state.errors.record(rc);
                    },
                    &sweep
                );
            }
            if (stop_after_release(sweep_rc) || !can_accept_run()) return close_return();
            // The one place the ordinary managed cleanup can state that it
            // completed. Read after the sweep's lock is gone, and only from
            // the ledger's own report: every release step returned zero, the
            // report is valid, and nothing is left quarantined or
            // release-unconfirmed. The fatal path never enters this branch, so
            // it can never produce this fact whatever it returns.
            SimplerWorkspaceReport proof_report{};
            const bool reported = workspace_.report(&proof_report);
            if (close_outcome.first_or_reset() == 0 && sweep_rc == 0 && reported &&
                proof_report.quarantined_blocks == 0 && proof_report.release_unconfirmed_blocks == 0) {
                teardown_proof_ = TeardownProof::SweptClean;
            }
        }
    }

    block_dim_ = 0;
    // Tied to stream_aicore_, destroyed above: a re-provisioned runner
    // re-queries rather than trusting the previous stream's limits.
    max_block_dim_ = 0;
    max_cube_cores_ = 0;
    max_vector_cores_ = 0;
    aicore_kernel_binary_.clear();
    for (auto &bank : arena_banks_) {
        bank->gm_heap->cached_size = 0;
        bank->gm_sm->cached_size = 0;
        bank->runtime_pool->cached_size = 0;
        bank->runtime_pool->instance_owner.reset();
        bank->runtime_pool->instance_heap_generation = 0;
    }
    if (abandon_device_resources) {
        LOG_WARN("Fatal teardown: host-side ownership cleared without further device calls");
    }
    if (close_outcome.has_reset()) close_fatal_rc_ = close_outcome.reset_error;
    return managed_a5 ? close_outcome.first_or_reset() : close_outcome.error_or_reset();
}

int DeviceRunnerBase::ensure_aicore_binary_registered() {
    std::lock_guard<std::mutex> lock(aicore_registration_mutex_);
    // Register the AICore binary once per context; reuse the cached handle
    // thereafter. CANN has no public rtUnregisterAllKernel, so re-registering
    // every run would pin another device-side copy of the ELF and quickly
    // exhaust HBM — surfaced in CI as 207001 at rtKernelLaunchWithHandleV2
    // with a 507899 cascade at rtStreamCreate.
    if (aicore_bin_handle_ == nullptr) {
        if (aicore_kernel_binary_.empty()) {
            LOG_ERROR("AICore kernel binary is empty");
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        rtDevBinary_t binary;
        std::memset(&binary, 0, sizeof(binary));
        binary.magic = RT_DEV_BINARY_MAGIC_ELF;
        binary.version = 0;
        binary.data = aicore_kernel_binary_.data();
        binary.length = aicore_kernel_binary_.size();
        int rc = rtRegisterAllKernel(&binary, &aicore_bin_handle_);
        if (rc != RT_ERROR_NONE) {
            LOG_ERROR("rtRegisterAllKernel failed: %d", rc);
            ACL_LOG_ERROR_DETAIL(rc);
            aicore_bin_handle_ = nullptr;
            return rc;
        }
    }

    return 0;
}

int DeviceRunnerBase::launch_aicore_kernel(rtStream_t stream, const KernelArgsHelper &helper) {
    const int registration_rc = ensure_aicore_binary_registered();
    if (registration_rc != 0) return registration_rc;
    // `AicoreLaunchArgs` is the host-side image of the entry's parameter list
    // and is defined per-arch beside the entry's ABI, in common/kernel_args.h.
    // The driver copies `argsSize` bytes during the launch call, so a stack
    // local satisfies its host-buffer lifetime requirement.
    AicoreRuntimePacket packet{};
    fill_shared_launch_args(packet.args, helper.args);
    fill_arch_launch_args(packet.args, helper.args);
    rtArgsEx_t rt_args{};
    rt_args.args = &packet;
    if (!helper.read_aicore_descriptor(packet.descriptor)) return PTO_RUNTIME_ERR_INTERNAL;
    rt_args.argsSize = sizeof(packet);

    rtTaskCfgInfo_t cfg = {};
    cfg.schemMode = RT_SCHEM_MODE_BATCH;

    int rc = rtKernelLaunchWithHandleV2(aicore_bin_handle_, 0, block_dim_, &rt_args, nullptr, stream, &cfg);
    if (rc != RT_ERROR_NONE) {
        LOG_ERROR("rtKernelLaunchWithHandleV2 failed: %d", rc);
        ACL_LOG_ERROR_DETAIL(rc);
        return rc;
    }

    return rc;
}

// =============================================================================
// run() sub-sequence helpers — head + tail chunks shared by both arches
// =============================================================================

const DeviceRunnerBase::DeviceRunTiming &DeviceRunnerBase::device_run_timing(uint32_t pipeline_slot) const {
    static const DeviceRunTiming kEmpty{};
    if (pipeline_slot >= device_run_timing_.size()) return kEmpty;
    return device_run_timing_[pipeline_slot];
}

void DeviceRunnerBase::release_device_run_timing(uint32_t pipeline_slot) {
    if (pipeline_slot >= device_timing_armed_.size()) return;
    device_timing_armed_[pipeline_slot] = false;
}

int DeviceRunnerBase::request_peer_cancel(const ActiveExecution &active) {
    if (!active.prepared) return PTO_RUNTIME_ERR_INVALID_STATE;
    const auto &result = active.prepared->kernel_args.run_result;
    std::lock_guard<std::mutex> lock(run_result_mu_);
    if (!result || !result->lease.initialized()) return PTO_RUNTIME_ERR_INVALID_STATE;
    // Even a failed copy may have changed GM. Keep the allocation for retries
    // until last use, then discard it instead of handing the flag to a new run.
    result->cancel_attempted = true;
    auto *storage = static_cast<NativeInvocationResultStorage *>(result->lease.device_ptr());
    const uint32_t requested = 1;
    return rtMemcpy(
        &storage->peer_cancel_requested, sizeof(requested), &requested, sizeof(requested), RT_MEMCPY_HOST_TO_DEVICE
    );
}

int DeviceRunnerBase::ensure_device_run_result_region(
    const NativeRunIdentity &identity, KernelArgsHelper &kernel_args, const DfxRunConfig &dfx, bool errors_only
) {
    const uint32_t pipeline_slot = identity.pipeline_slot;
    kernel_args.args.run_result_data_base = 0;
    if (pipeline_slot >= submission_storage_.size()) {
        LOG_ERROR("run-result region: pipeline slot %u is out of range", pipeline_slot);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (execution_mode_latch().is_kernel() && !dfx.diagnostics_any()) return 0;
    std::lock_guard<std::mutex> lock(run_result_mu_);
    auto &result = kernel_args.run_result;
    if (!result || !result->lease.device_ptr()) {
        auto fresh = std::make_shared<OnboardRunResult>(pipeline_slot);
        outstanding_results_.insert(fresh);
        result = std::move(fresh);
    } else if (result->pipeline_slot != pipeline_slot) {
        return PTO_RUNTIME_ERR_INVALID_STATE;
    }
    bool free_failure = false;
    const int acquire_rc =
        reported_pool_.acquire(pipeline_slot, sizeof(NativeInvocationResultStorage), result->lease, &free_failure);
    if (acquire_rc != 0) {
        if (result->lease.device_ptr() == nullptr) {
            outstanding_results_.erase(result);
            result.reset();
        }
        if (requires_device_reset(acquire_rc)) {
            note_device_unusable(acquire_rc);
            return acquire_rc;
        }
        // Checked frees preserve the platform status in both execution modes.
        return free_failure || execution_mode_latch().is_kernel() ? acquire_rc : PTO_RUNTIME_ERR_INTERNAL;
    }
    if (errors_only && !dfx.diagnostics_any() && !execution_mode_latch().is_kernel() &&
        result->lease.follows_success()) {
        // The previous invocation cannot have left Error. AICPU invalidates Ok on entry.
        result->errors_only = true;
        result->lease.mark_initialized();
    }
    if (!result->lease.initialized()) {
        // Readers of success need an undecided record even if AICPU never enters.
        // Only a cold allocation needs its evidence and cancellation lines initialized.
        const NativeInvocationResultStorage cold{};
        const size_t bytes = result->lease.reused() ? sizeof(cold.result.verdict) : sizeof(cold);
        const int rc = rtMemcpy(result->lease.device_ptr(), bytes, &cold, bytes, RT_MEMCPY_HOST_TO_DEVICE);
        if (rc != 0) {
            if (requires_device_reset(rc)) note_device_unusable(rc);
            return rc;
        }
        result->lease.mark_initialized();
    }
    kernel_args.args.run_result_data_base = reinterpret_cast<uint64_t>(result->lease.device_ptr());
    return 0;
}

int DeviceRunnerBase::release_frequency_ring(bool abandon_device_resources) {
    frequency_ring_ready_ = false;
    if (!abandon_device_resources && frequency_ring_) {
        if (const int rc = mem_alloc_.free(frequency_ring_); rc != 0) return rc;
    }
    frequency_ring_ = nullptr;
    return 0;
}

simpler::dfx::FrequencyReader DeviceRunnerBase::frequency_reader(const simpler::dfx::FrequencyCpus &cpus) noexcept try {
    aclrtContext context = nullptr;
    if (const int rc = aclrtGetCurrentContext(&context); rc != 0 || !context) {
        LOG_WARN("ChipSwimlane: no context for AI Core frequency sampling on device %d (rc=%d)", device_id_, rc);
        return {};
    }
    if (!frequency_ring_ready_) {
        using Ring = simpler::dfx::FrequencyRing;
        if (std::none_of(std::begin(cpus.physical), std::end(cpus.physical), [](auto id) {
                return id != 0;
            }))
            return {};
        // A failed rollback still owns storage. Never publish or overwrite its address.
        if (frequency_ring_ && release_frequency_ring(false) != 0) return {};
        int rc = 0;
        frequency_ring_ = static_cast<Ring *>(mem_alloc_.alloc(sizeof(Ring), &rc));
        const char *stage = "allocation";
        if (frequency_ring_ && rc == 0) {
            stage = "reset";
            rc = device_memset(frequency_ring_, 0, offsetof(Ring, samples));
            if (rc == 0) {
                stage = "topology upload";
                rc = copy_to_device(&frequency_ring_->cpus, &cpus, sizeof(cpus));
            }
        }
        if (!frequency_ring_ || rc != 0) {
            LOG_WARN("ChipSwimlane: frequency ring %s failed on device %d (rc=%d)", stage, device_id_, rc);
            (void)release_frequency_ring(false);
            return {};
        }
        frequency_ring_ready_ = true;
    }
    return {
        frequency_ring_,
        [this, context, kernel = execution_mode_latch().is_kernel()](void *dst, const void *src, size_t bytes) -> int {
            if (const int rc = aclrtSetCurrentContext(context); rc != 0) return rc;
            if (!kernel) return copy_from_device(dst, src, bytes);
            // The writer can overlap an unrelated GLOBAL capture on this context.
            auto mode = ACL_MODEL_RI_CAPTURE_MODE_RELAXED;
            if (const int rc = aclmdlRICaptureThreadExchangeMode(&mode); rc != 0) return rc;
            const int rc = copy_from_device(dst, src, bytes);
            const int restore = aclmdlRICaptureThreadExchangeMode(&mode);
            return rc != 0 ? rc : restore;
        }
    };
} catch (...) {
    LOG_WARN("ChipSwimlane: cannot initialize frequency reader on device %d", device_id_);
    return {};
}

int DeviceRunnerBase::bind_dfx_execution(KernelArgs &args, uint32_t features) {
    args.dfx_enabled_features = features;
    if (features == 0) {
        args.dfx_execution_control = 0;
        return 0;
    }
    if (args.dfx_recording_key == 0) args.dfx_recording_key = dfx_execution_.allocate_recording_key();
    if (args.dfx_recording_key == 0) return SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL;
    std::lock_guard<std::mutex> lock(dfx_execution_setup_mu_);
    if (dfx_execution_gm_ == nullptr) {
        void *device = mem_alloc_.alloc(sizeof(DfxExecutionEndQueue));
        if (device == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
        RAIIScopeGuard free_on_failure([&] {
            (void)mem_alloc_.free(device);
        });
        if (!dfx_execution_.start(
                device,
                [this](void *dst, const void *src, size_t size) {
                    return copy_to_device(dst, src, size);
                },
                [this](void *dst, const void *src, size_t size) {
                    return copy_from_device(dst, src, size);
                },
                [this](std::function<void()> fn) {
                    if (!execution_mode_latch().is_kernel()) return create_thread(std::move(fn));
                    // Global capture rejects unrelated synchronous GM polls.
                    // Only this dedicated reader accesses the END ring. Its
                    // copies do not touch model data or the caller's stream.
                    return create_thread([read = std::move(fn)] {
                        auto mode = ACL_MODEL_RI_CAPTURE_MODE_RELAXED;
                        const int exchange = aclmdlRICaptureThreadExchangeMode(&mode);
                        if (exchange != 0) LOG_WARN("DFX reader capture mode exchange failed: %d", exchange);
                        read();
                        if (exchange == 0) (void)aclmdlRICaptureThreadExchangeMode(&mode);
                    });
                }
            ))
            return PTO_RUNTIME_ERR_INTERNAL;
        dfx_execution_gm_ = device;
        free_on_failure.dismiss();
    }
    args.dfx_execution_control = reinterpret_cast<uint64_t>(dfx_execution_gm_);
    return 0;
}

int DeviceRunnerBase::open_dfx_execution(const KernelArgs &args) {
    if (args.dfx_enabled_features == 0) return 0;
    if (!dfx_execution_.open(args.dfx_recording_key, args.dfx_enabled_features)) return PTO_RUNTIME_ERR_INTERNAL;
    // Core Swimlane on A5 allocates its required backing after the END queue.
    if (args.dfx_enabled_features & dfx_feature_bit(DfxExecutionFeature::ChipSwimlane))
        chip_swimlane_collector_.bind_frequency();
    return 0;
}

const DfxExecutionEndRecord *DeviceRunnerBase::program_dfx_end(const PreparedExecution &prepared) const {
    return prepared.dfx_execution_ends.size() == 1 ? &prepared.dfx_execution_ends.front() : nullptr;
}

int DeviceRunnerBase::settle_dfx_execution(PreparedExecution &prepared, bool device_execution_complete) {
    const auto &args = prepared.kernel_args.args;
    if (args.dfx_enabled_features == 0 || prepared.caller_owns_submission) return 0;
    if (prepared.dfx_execution_sealed) return program_dfx_end(prepared) != nullptr ? 0 : PTO_RUNTIME_ERR_INTERNAL;
    prepared.dfx_execution_sealed = true;
    const uint64_t key = args.dfx_recording_key;
    if (!device_execution_complete) {
        dfx_execution_.abandon(key);
        return 0;
    }
    if (!dfx_execution_.seal(key, timeout_config_.stream_sync_timeout_ms, prepared.dfx_execution_ends)) {
        LOG_ERROR("DFX execution completion could not be read");
        dfx_execution_.abandon(key);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    const auto *end = program_dfx_end(prepared);
    if (end == nullptr) {
        LOG_ERROR("DFX received %zu execution ends for one Program run", prepared.dfx_execution_ends.size());
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    bool accepted = true;
    if (prepared.dfx.chip_swimlane_enabled()) accepted = chip_swimlane_collector_.accept_execution_end(*end);
    if (prepared.dfx.dump_args_enabled()) accepted = dump_collector_.settle_execution_end(key, *end) && accepted;
    if (prepared.dfx.pmu_enabled) accepted = pmu_collector_.settle_execution_end(key, *end) && accepted;
    if (prepared.dfx.scope_stats_enabled) accepted = scope_stats_collector_.settle_execution_end(key, *end) && accepted;
    return accepted ? 0 : PTO_RUNTIME_ERR_INTERNAL;
}

uint64_t DeviceRunnerBase::arm_chip_swimlane_run_terminal_bank(uint64_t recording_key) {
    // Zero means "publish no snapshot". Every path that cannot resolve a bank —
    // swimlane off, collector not initialized, no free bank, no run identity —
    // returns it rather than letting the device derive an address.
    const int bank = chip_swimlane_collector_.acquire_run_terminal_bank(recording_key);
    if (bank < 0) return 0;
    void *armed = chip_swimlane_collector_.arm_run_terminal_bank(static_cast<uint32_t>(bank), recording_key);
    if (armed == nullptr) {
        // The acquire above took the bank and nothing was armed into it, so no
        // producer can reach that address and the credit is proved free. Keeping
        // it would retire one of the three banks per failed arm, and the run
        // publishing no snapshot is already the reported outcome.
        chip_swimlane_collector_.release_run_terminal_bank(recording_key);
        return 0;
    }
    return reinterpret_cast<uint64_t>(armed);
}

int DeviceRunnerBase::read_device_run_result(const OnboardRunResultHandle &result, bool failure_only) {
    if (!result) return 0;
    std::unique_lock<std::mutex> lock(run_result_mu_);
    // A recording can replay without host re-entry. Its prefix cannot
    // identify a replay that failed before entry. Read its history at close.
    if (!result->lease.initialized() || result->retain_evidence) return 0;
    const auto decided = [&] {
        if (result->read == RunRecordRead::NotAttempted) return false;
        // An early SDK observation cannot consume a live notice's retry.
        if (!failure_only) return true;
        return result->read == RunRecordRead::Ok &&
               device_run_result_terminal(result->region).state != DeviceRunTerminalState::Undecided;
    };
    if (decided()) return result->transfer_rc;
    const void *source = result->lease.device_ptr();
    // The observer or recovery pin retains this allocation across the SDK
    // call, so other executions can still make progress.
    lock.unlock();
    DeviceRunResultRegion region{};
    if (failure_only) {
        // Live observation can overlap publication. Wait for the commit before
        // copying any payload, regardless of the DMA engine's read order.
        const int rc =
            rtMemcpy(&region.verdict, sizeof(region.verdict), source, sizeof(region.verdict), RT_MEMCPY_DEVICE_TO_HOST);
        if (rc != 0 || region.verdict != static_cast<uint32_t>(DeviceRunVerdict::Error)) return rc;
    }
    const int rc = rtMemcpy(&region, sizeof(region), source, sizeof(region), RT_MEMCPY_DEVICE_TO_HOST);
    if (failure_only && (rc != 0 || device_run_result_terminal(region).state != DeviceRunTerminalState::Failed))
        return rc;
    lock.lock();
    if (decided()) return result->transfer_rc;
    // A retained Ok cannot distinguish this invocation from one that never entered.
    if (result->errors_only && rc == 0 && region.verdict != static_cast<uint32_t>(DeviceRunVerdict::Error)) return 0;
    result->region = rc == 0 ? region : DeviceRunResultRegion{};
    result->transfer_rc = rc;
    result->read = rc == 0 ? RunRecordRead::Ok : RunRecordRead::Failed;
    if (rc != 0) {
        LOG_WARN("rtMemcpy(run_result) D2H failed: %d", rc);
        ACL_LOG_ERROR_DETAIL(rc);
    }
    return rc;
}

DeviceRunnerBase::ResultRegionSnapshot
DeviceRunnerBase::result_region_snapshot(const OnboardRunResultHandle &result) const {
    std::lock_guard<std::mutex> lock(run_result_mu_);
    if (!result || !result->lease.device_ptr()) return {};
    return {
        true,
        result->lease.device_ptr(),
        result->lease.initialized(),
        result->retain_evidence,
        result->evidence_observed,
        result->observed_evidence
    };
}

void DeviceRunnerBase::set_result_retain_evidence(const OnboardRunResultHandle &result) {
    std::lock_guard<std::mutex> lock(run_result_mu_);
    if (result) result->retain_evidence = true;
}

int DeviceRunnerBase::read_result_evidence(OnboardRunResult &storage) {
    if (!storage.lease.initialized() || !storage.retain_evidence || storage.evidence_observed) return 0;
    NativeInvocationEvidence evidence;
    const auto *address =
        static_cast<const uint8_t *>(storage.lease.device_ptr()) + offsetof(NativeInvocationResultStorage, evidence);
    const int read_rc = rtMemcpy(&evidence, sizeof(evidence), address, sizeof(evidence), RT_MEMCPY_DEVICE_TO_HOST);
    if (read_rc != 0) {
        LOG_WARN("rtMemcpy(run_result evidence) D2H failed: %d", read_rc);
        ACL_LOG_ERROR_DETAIL(read_rc);
        return read_rc;
    }
    storage.observed_evidence = evidence.read_after_exit();
    storage.evidence_observed = true;
    last_observed_result_region_.found = true;
    last_observed_result_region_.device_ptr = storage.lease.device_ptr();
    last_observed_result_region_.initialized = storage.lease.initialized();
    last_observed_result_region_.retain_evidence = storage.retain_evidence;
    last_observed_result_region_.evidence_observed = true;
    last_observed_result_region_.observed_evidence = storage.observed_evidence;
    if (storage.observed_evidence.kind != NativeInvocationEvidence::Kind::None) {
        LOG_ERROR(
            "native invocation evidence: kind=%u code=%d source=%u faults=%llu",
            static_cast<unsigned>(storage.observed_evidence.kind), storage.observed_evidence.terminal.code,
            static_cast<unsigned>(storage.observed_evidence.terminal.source),
            static_cast<unsigned long long>(storage.observed_evidence.fault_count)
        );
    }
    return 0;
}

int DeviceRunnerBase::finalize_device_run_results(simpler::DeviceReleaseOutcome *outcome_out) {
    std::lock_guard<std::mutex> lock(run_result_mu_);
    // An unread replay tail keeps the entire set available for a close retry.
    for (const auto &result : outstanding_results_) {
        if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
        const int rc = read_result_evidence(*result);
        if (rc != 0) {
            if (requires_device_reset(rc)) note_device_unusable(rc);
            if (outcome_out != nullptr) (void)outcome_out->record(rc);
            return rc;
        }
    }
    simpler::DeviceReleaseOutcome outcome;
    auto finish = [&]() {
        if (outcome_out != nullptr) (void)outcome_out->merge(outcome);
        return outcome.error_or_reset();
    };
    for (auto it = outstanding_results_.begin(); it != outstanding_results_.end();) {
        if (!can_accept_run()) {
            const int rc = finish();
            return rc != 0 ? rc : PTO_RUNTIME_ERR_INVALID_STATE;
        }
        const int rc = reported_pool_.release((*it)->lease);
        if (rc == 0) {
            it = outstanding_results_.erase(it);
        } else {
            ++it;
            if (!outcome.record(rc)) {
                note_device_unusable(rc);
                return finish();
            }
        }
    }
    if (!can_accept_run()) {
        const int rc = finish();
        return rc != 0 ? rc : PTO_RUNTIME_ERR_INVALID_STATE;
    }
    auto stopped = [](void *ctx) -> bool {
        return !static_cast<DeviceRunnerBase *>(ctx)->can_accept_run();
    };
    simpler::DeviceReleaseOutcome pool_outcome;
    const int pool_rc = reported_pool_.finalize(&pool_outcome, stopped, this);
    (void)outcome.merge(pool_outcome);
    if (!outcome.record(pool_rc)) note_device_unusable(pool_rc);
    const int final_rc = finish();
    if (!can_accept_run()) return final_rc != 0 ? final_rc : PTO_RUNTIME_ERR_INVALID_STATE;
    return final_rc;
}

int DeviceRunnerBase::release_device_run_result(
    const OnboardRunResultHandle &result, bool last_use_proved, bool observed_success
) {
    if (!last_use_proved || !result) return 0;
    std::lock_guard<std::mutex> lock(run_result_mu_);
    if (!result->lease.device_ptr()) return 0;
    // A poisoned context retains the region until verified reset or quarantine,
    // without issuing a D2H evidence copy on an unusable device.
    if (!can_accept_run()) return 0;
    const int evidence_rc = read_result_evidence(*result);
    if (evidence_rc != 0) {
        if (requires_device_reset(evidence_rc)) note_device_unusable(evidence_rc);
        return evidence_rc;
    }
    if (!can_accept_run()) return 0;
    const bool reuse = !result->retain_evidence && !result->cancel_attempted;
    // Never carry a contradictory or unreadable record across calls.
    const bool success =
        observed_success && (result->read == RunRecordRead::NotAttempted ||
                             (result->read == RunRecordRead::Ok &&
                              device_run_result_terminal(result->region).state == DeviceRunTerminalState::Succeeded));
    const int rc = reuse ? reported_pool_.recycle(result->pipeline_slot, result->lease, success) :
                           reported_pool_.release(result->lease);
    if (rc == 0) outstanding_results_.erase(result);
    else if (requires_device_reset(rc)) note_device_unusable(rc);
    return rc;
}

RunRecordRead DeviceRunnerBase::device_run_result_read_status(const OnboardRunResultHandle &result) const {
    std::lock_guard<std::mutex> lock(run_result_mu_);
    return result ? result->read : RunRecordRead::NotAttempted;
}

DeviceRunTerminal DeviceRunnerBase::device_run_terminal(const OnboardRunResultHandle &result) const {
    std::lock_guard<std::mutex> lock(run_result_mu_);
    DeviceRunTerminal undecided;
    if (!result || result->read == RunRecordRead::NotAttempted) {
        undecided.reason = "no read taken for this run";
        return undecided;
    }
    if (result->read == RunRecordRead::Failed) {
        undecided.reason = "result read-back failed";
        return undecided;
    }
    return device_run_result_terminal(result->region);
}

// Only A5 carries a phase generation in its launch header. The generation
// belongs to the allocation, so retaining a recording also retains its reset.
template <typename Args>
static int prepare_phase_buffer(PreparedSubmissionStorage &storage, Args &args) {
    if constexpr (std::string_view{SIMPLER_PLATFORM_NAME} == "a5") {
        if (++storage.phase_generation == 0) ++storage.phase_generation;
        args.phase_generation = storage.phase_generation;
        return 0;
    } else {
        constexpr int kThreads = PLATFORM_MAX_AICPU_THREADS_JUST_FOR_LAUNCH;
        using BufferImage = DevicePhaseBufferStorage<kThreads>;
        static const BufferImage init = [] {
            BufferImage image{};
            reset_device_phase_buffer(&image, kThreads);
            return image;
        }();
        return storage.args.staged_launch_metadata.append({storage.device_wall, &init, sizeof(init)});
    }
}

int DeviceRunnerBase::ensure_device_wall_buffer(uint32_t pipeline_slot, KernelArgsHelper &kernel_args) {
    kernel_args.args.device_wall_data_base = 0;
    if (pipeline_slot >= submission_storage_.size() ||
        !device_phase_capture_enabled(host_clock_alignment_log_required(pipeline_slot)))
        return 0;
    if (device_timing_armed_[pipeline_slot]) {
        LOG_WARN(
            "device_phase slot %u still holds an unconsumed result; disabling phase capture this run", pipeline_slot
        );
        return 0;
    }
    constexpr int kThreads = PLATFORM_MAX_AICPU_THREADS_JUST_FOR_LAUNCH;
    using BufferImage = DevicePhaseBufferStorage<kThreads>;
    static_assert(sizeof(BufferImage) == device_phase_buffer_bytes(kThreads), "device-phase buffer layout drift");
    void *&slot_ptr = submission_storage_[pipeline_slot]->device_wall;
    if (slot_ptr == nullptr) slot_ptr = allocate_tensor(sizeof(BufferImage));
    if (slot_ptr == nullptr) return 0;
    const int rc = prepare_phase_buffer(*submission_storage_[pipeline_slot], kernel_args.args);
    if (rc != 0) return rc;
    kernel_args.args.device_wall_data_base = reinterpret_cast<uint64_t>(slot_ptr);
    return 0;
}

int DeviceRunnerBase::resolve_block_dim() {
    if (max_block_dim_ < 1) {
        LOG_ERROR(
            "block_dim ceiling not resolved (cube=%u, vector=%u); ensure_device_initialized must run first",
            max_cube_cores_, max_vector_cores_
        );
        return -1;
    }
    LOG_INFO("block_dim resolved to %d (cube=%u, vector=%u)", max_block_dim_, max_cube_cores_, max_vector_cores_);
    return max_block_dim_;
}

int DeviceRunnerBase::prepare_launch_shape(Runtime &runtime, const CallConfig &config) {
    int block_dim = resolve_block_dim();
    if (block_dim < 0) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    int num_aicore = block_dim * cores_per_blockdim_;
    if (num_aicore > RUNTIME_MAX_WORKER) {
        LOG_ERROR("block_dim (%d) exceeds RUNTIME_MAX_WORKER (%d)", block_dim, RUNTIME_MAX_WORKER);
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    runtime.set_worker_count(num_aicore);
    runtime.dev.chip_swimlane_level = static_cast<uint32_t>(config.enable_chip_swimlane);
    runtime.dev.dump_args_level = static_cast<uint32_t>(config.enable_dump_args);

    // First `block_dim` cores are AIC; remaining ~2/3 are AIV. The rule is host
    // state: every consumer of it runs on the host and needs it before any core
    // has reported. `RuntimeSharedState::workers` is not written here — it sits outside the
    // per-run uploaded prefix, the device owns every word of it once the block
    // has been initialized, and a host store would only be published by
    // accident on a block's first publication.
    runtime.set_core_type_rule(num_aicore, block_dim);
    return 0;
}

void DeviceRunnerBase::activate_launch_shape(const Runtime &runtime) {
    // Read by the AICore launch below it, in the same launch transaction, so it
    // describes the run being submitted. Nothing after a launch reads it: a
    // run's own core count travels with the run.
    block_dim_ = runtime.get_worker_count() / cores_per_blockdim_;
}

int DeviceRunnerBase::sync_stream_pair(rtStream_t aicpu_stream, rtStream_t aicore_stream) {
    LOG_INFO("=== aclrtSynchronizeStreamWithTimeout AICPU stream ===");
    int rc;
    {
        STRACE("chip.run.wait_aicpu_stream");
        rc = aclrtSynchronizeStreamWithTimeout(aicpu_stream, timeout_config_.stream_sync_timeout_ms);
    }
    trace_stream_return("AICPU", aicpu_stream, rc, timeout_config_.stream_sync_timeout_ms);
    if (rc == ACL_ERROR_RT_STREAM_SYNC_TIMEOUT) {
        LOG_ERROR(
            "Stream sync timeout: stream=AICPU timeout_ms=%d device_id=%d block_dim=%d",
            timeout_config_.stream_sync_timeout_ms, device_id_, block_dim_
        );
        ACL_LOG_ERROR_DETAIL(rc);
        return rc;
    }
    if (rc != 0) {
        LOG_ERROR("aclrtSynchronizeStreamWithTimeout (AICPU) failed: %d", rc);
        ACL_LOG_ERROR_DETAIL(rc);
        return rc;
    }

    LOG_INFO("=== aclrtSynchronizeStreamWithTimeout AICore stream ===");
    {
        STRACE("chip.run.wait_aicore_stream");
        rc = aclrtSynchronizeStreamWithTimeout(aicore_stream, timeout_config_.stream_sync_timeout_ms);
    }
    trace_stream_return("AICore", aicore_stream, rc, timeout_config_.stream_sync_timeout_ms);
    if (rc == ACL_ERROR_RT_STREAM_SYNC_TIMEOUT) {
        LOG_ERROR(
            "Stream sync timeout: stream=AICore timeout_ms=%d device_id=%d block_dim=%d",
            timeout_config_.stream_sync_timeout_ms, device_id_, block_dim_
        );
        ACL_LOG_ERROR_DETAIL(rc);
        return rc;
    }
    if (rc != 0) {
        LOG_ERROR("aclrtSynchronizeStreamWithTimeout (AICore) failed: %d", rc);
        ACL_LOG_ERROR_DETAIL(rc);
        return rc;
    }
    return 0;
}

namespace {

const char *stream_role_name(RunCompletionFence::StreamRole role) {
    return role == RunCompletionFence::StreamRole::Aicore ? "AICore" : "AICPU";
}

}  // namespace

DeviceRunnerBase::RunStreams DeviceRunnerBase::borrowed_run_streams() const {
    return {
        kernel_exec_state_.hidden_stream(KernelStreamKind::Aicpu),
        kernel_exec_state_.hidden_stream(KernelStreamKind::Aicore)
    };
}

// The portable Worker resolves this SDK call from the selected runtime DSO.
// Its opaque status storage uses this SDK's 32-bit enum representation.
static_assert(sizeof(aclmdlRICaptureStatus) == sizeof(uint32_t));
static_assert(alignof(aclmdlRICaptureStatus) == alignof(uint32_t));
static_assert(ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE == 1);

int DeviceRunnerBase::validate_caller_stream(rtStream_t caller, bool reject_capture) {
    if (caller == nullptr) return PTO_RUNTIME_ERR_INVALID_STATE;
    int rc = enter_run_thread();
    if (rc != 0 || (execution_mode_latch().is_kernel() && !reject_capture)) return rc;
    aclmdlRICaptureStatus status = ACL_MODEL_RI_CAPTURE_STATUS_NONE;
    aclmdlRI model = nullptr;
    rc = aclmdlRICaptureGetInfo(caller, &status, &model);
    if (rc != 0) return rc;
    if (status != ACL_MODEL_RI_CAPTURE_STATUS_NONE) return PTO_RUNTIME_ERR_UNSUPPORTED;
    return 0;
}

bool DeviceRunnerBase::caller_diagnostics_supported(const PreparedExecution &prepared) const {
    const auto &dfx = prepared.dfx;
    if (!dfx.diagnostics_any()) return true;
    if (dfx.core_swimlane_enabled() || (dfx.dep_gen_enabled && !dep_gen_host_graph_active()) ||
        dfx.output_prefix.empty())
        return false;
    return (!dfx.chip_swimlane_enabled() || supports_caller_swimlane()) &&
           (!dfx.dump_args_enabled() || supports_caller_args_dump()) && (!dfx.pmu_enabled || supports_caller_pmu()) &&
           (!dfx.scope_stats_enabled || (supports_caller_scope_stats() && prepared.scope_stats_capacity.required &&
                                         prepared.scope_stats_capacity.complete()));
}

int DeviceRunnerBase::prepare_caller_submission(void *owner, PreparedExecution &prepared) {
    const uint32_t features = prepared.dfx.device_features(!dep_gen_host_graph_active());
    if (!execution_mode_latch().is_kernel() || (features != 0 && !prepared.diagnostic_window_open))
        return PTO_RUNTIME_ERR_UNSUPPORTED;
    if (!prepared.prepared_use || !prepared.streams.ready()) return PTO_RUNTIME_ERR_INVALID_STATE;
    if (!caller_device_buffers_.retain_reference(owner, static_cast<uint64_t>(prepared.pipeline_slot) + 1))
        return PTO_RUNTIME_ERR_INVALID_STATE;
    prepared.caller_owns_submission = true;
    if (prepared.kernel_args.args.run_result_data_base != 0)
        set_result_retain_evidence(prepared.kernel_args.run_result);
    return 0;
}

void DeviceRunnerBase::yield_caller_submission(void *owner, const NativeRunIdentity &identity) {
    caller_device_buffers_.detach_reference(owner);
    caller_device_buffers_.release_slot(static_cast<uint64_t>(identity.pipeline_slot) + 1);
    release_device_run_timing(identity.pipeline_slot);
    release_native_run(owner);
    release_native_run_reservation(owner);
}

int DeviceRunnerBase::finish_caller_submission(ActiveExecution &active) {
    const auto &prepared = *active.prepared;
    const int rc =
        active.progress == LaunchProgress::Partial ?
            sync_stream_pair(prepared.streams.aicpu, prepared.streams.aicore) :
            aclrtSynchronizeStreamWithTimeout(prepared.caller_stream, timeout_config_.stream_sync_timeout_ms);
    if (rc != 0) return rc;
    auto &storage = *prepared.prepared_use->resources()->submission_;
    int retire_rc = storage.caller_order->confirm_caller_drained(prepared.identity);
    if (retire_rc == 0) retire_rc = storage.caller_order->retire(prepared.identity);
    if (retire_rc == 0) retire_rc = storage.fence->retire(prepared.identity);
    if (retire_rc == 0) note_prepared_waits_consumed(prepared.prepared_use);
    return retire_rc;
}

int DeviceRunnerBase::queue_program_inputs(const PreparedExecution &prepared, LaunchProgressSink &sink) {
    if (prepared.program_uploads.empty()) return 0;
#if SIMPLER_HOST_STRACE
    char attrs[SIMPLER_HOST_SPAN_ATTRIBUTES_CAPACITY]{};
    if (unified_log_host_span_enabled()) {
        size_t bytes = 0;
        bool shared = true;
        for (const auto &part : prepared.program_uploads) {
            bytes += part.bytes;
            shared &= !part.source.owner_before(program_input_pool_) && !program_input_pool_.owner_before(part.source);
        }
        simpler::host_trace::format_attributes(
            attrs, "h2d_count=", prepared.program_uploads.size(), " h2d_bytes=", bytes, " shared_pool=", int(shared)
        );
    }
    STRACE_A("chip.run.launch.enqueue_program_inputs", attrs);
#endif
    // Run-private inputs can overlap the predecessor. AICPU consumes them in
    // stream order and queue_run_entry forks AICore after these submissions.
    // Even a failed enqueue may have reached the device and requires a drain.
    sink.mark_submitted();
    for (const auto &upload : prepared.program_uploads) {
        const int rc = aclrtMemcpyAsync(
            upload.destination, upload.bytes, upload.source.get(), upload.bytes, ACL_MEMCPY_HOST_TO_DEVICE,
            prepared.streams.aicpu
        );
        if (rc != 0) {
            LOG_ERROR("Program input upload failed: %d (%zu bytes)", rc, upload.bytes);
            return rc;
        }
    }
    return 0;
}

int DeviceRunnerBase::queue_run_entry(
    PreparedExecution &prepared, LaunchProgressSink &sink, std::function<int()> after_publish
) {
    return submission_storage_[prepared.pipeline_slot]->caller_order->fork(prepared.identity, sink, [&] {
        int rc = publish_for_launch(prepared.kernel_args, prepared.streams.aicpu, sink);
        if (rc == 0 && prepared.sample.base != nullptr) {
            // A launch that never reaches the AICPU must not inherit a successful sample.
            sink.mark_submitted();
            rc = aclrtMemsetAsync(
                prepared.sample.base, prepared.sample.bytes, 0, prepared.sample.bytes, prepared.streams.aicpu
            );
        }
        if (rc == 0 && after_publish) rc = after_publish();
        return rc;
    });
}

int DeviceRunnerBase::queue_caller_exit(const PreparedExecution &prepared) {
    if (prepared.caller_stream == nullptr) return 0;
    return submission_storage_[prepared.pipeline_slot]->caller_order->join(
        prepared.identity, run_fence(prepared.pipeline_slot)
    );
}

namespace {
template <typename RuntimeType>
auto prepared_shared_resources(const RuntimeType &runtime, int) -> decltype(runtime.prepared_shared_resources()) {
    return runtime.prepared_shared_resources();
}
template <typename RuntimeType>
std::vector<std::shared_ptr<const void>> prepared_shared_resources(const RuntimeType &, long) {
    return {};
}
}  // namespace

int DeviceRunnerBase::retain_prepared_run_resources(
    PreparedExecution &prepared, RegionBanks banks, int32_t callable_id
) {
    std::shared_ptr<const void> streams;
    const int streams_rc = prepare_execution_streams(prepared, &streams);
    if (streams_rc != 0) return streams_rc;
    std::lock_guard<std::mutex> storage_lock(prepared_storage_mutex_);
    const uint32_t slot = prepared.pipeline_slot;
    if (slot >= run_image_stagings_.size() || prepared.prepared_use) return PTO_RUNTIME_ERR_INVALID_STATE;
    std::vector<std::shared_ptr<ArenaRegion>> selected;
    std::vector<WorkspaceManager::BackingLease> leases;
    for (size_t i = 0; i < 3; ++i) {
        const uint32_t bank_id = bank_for_region(banks, i);
        if (bank_id >= arena_banks_.size()) return PTO_RUNTIME_ERR_INVALID_STATE;
        const auto &region = arena_bank(bank_id).region(i);
        // A zero-sized region has no consumer; pooled heap backing lives in
        // ScratchPool and is held by its own lease below.
        void *raw = region->arena.raw_backing();
        if (raw == nullptr) continue;
        if (workspace_.owns(raw)) {
            auto lease = workspace_.retain_backing(raw);
            if (!lease) return PTO_RUNTIME_ERR_INVALID_STATE;
            leases.push_back(std::move(lease));
        }
        selected.push_back(region);
    }
    auto heap_lease = take_heap_lease(slot);
    auto release_heap_on_fail = RAIIScopeGuard([&]() {
        leases.clear();
        if (heap_lease.valid() && heap_pool_) heap_pool_->release(heap_lease);
    });
    if (heap_lease.valid() && workspace_.owns(heap_lease.raw)) {
        auto lease = workspace_.retain_backing(heap_lease.raw);
        if (!lease) return PTO_RUNTIME_ERR_INVALID_STATE;
        leases.push_back(std::move(lease));
    }
    // The set's committed footprint, taken while every source is still named
    // here: the heap lease moves into the published resources below.
    RunResourceCost cost;
    if (heap_lease.valid()) {
        cost.heap_bytes = heap_lease.capacity;
    } else if (arena_banks_[banks.heap]->gm_heap->arena.is_committed()) {
        cost.heap_bytes = arena_banks_[banks.heap]->gm_heap->arena.total_size();
    }
    cost.image_bytes = arena_banks_[banks.image]->runtime_pool->arena.total_size();
    cost.shared_memory_bytes = arena_banks_[banks.sm]->gm_sm->arena.total_size();
    auto &scheduler_storage = scheduler_state_storage_[slot];
    prepared.sample = std::exchange(scheduler_storage.sample, SampleRegion{});
    auto &scheduler = scheduler_storage.execution.device;
    auto &scheduler_profile = scheduler_storage.profiling.device;
    if (scheduler) cost.scheduler_bytes = scheduler->device_capacity();
    cost.reported_bytes = prepared.sample.device_capacity;
    if (scheduler_profile) cost.reported_bytes += scheduler_profile->device_capacity();
    {
        std::lock_guard<std::mutex> result_lock(run_result_mu_);
        if (prepared.kernel_args.run_result) cost.reported_bytes += prepared.kernel_args.run_result->lease.bytes();
    }
    const bool image_in_launch = prepared.kernel_args.has_execution_image();
    auto resources = std::make_shared<PreparedRunResources>(
        image_in_launch ? nullptr : run_image_stagings_[slot], std::move(scheduler), std::move(selected),
        std::move(leases)
    );
    resources->take_heap_lease(heap_pool_, heap_lease);
    heap_lease = {};
    if (callable_id >= 0) {
        auto callable = callables_.find(callable_id);
        if (callable == callables_.end()) return PTO_RUNTIME_ERR_INVALID_STATE;
        resources->callable_ = callable->second.use;
    }
    auto temporary = temporary_storage_[slot];
    cost.held_retained_staging = temporary->base != nullptr;
    if (temporary->base != nullptr && workspace_.owns(temporary->base)) {
        temporary->backing = workspace_.retain_backing(temporary->base);
        if (!temporary->backing) return PTO_RUNTIME_ERR_INVALID_STATE;
    }
    resources->streams_ = std::move(streams);
    resources->hold_temporary(std::move(temporary));
    resources->submission_ = submission_storage_[slot];
    auto shared = prepared_shared_resources(*prepared.runtime, 0);
    if (scheduler_profile) shared.push_back(std::move(scheduler_profile));
    resources->retain_shared_resources(std::move(shared));
    auto use = std::make_shared<PreparedRunUse>(std::move(resources));
    prepared_uses_.reserve(prepared_uses_.size() + 1);
    prepared_resource_owners_.erase(
        std::remove_if(
            prepared_resource_owners_.begin(), prepared_resource_owners_.end(),
            [](const auto &owner) {
                return owner.expired();
            }
        ),
        prepared_resource_owners_.end()
    );
    prepared_resource_owners_.push_back(use->resources());
    prepared_uses_.push_back(use);
    prepared.prepared_use = std::move(use);
    run_resource_costs_[slot] = cost;
    return 0;
}

int DeviceRunnerBase::prepare_caller_resources(PreparedExecution &prepared) {
    if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
    if (!caller_diagnostics_supported(prepared)) return PTO_RUNTIME_ERR_UNSUPPORTED;
    int rc = prepare_submission_resources(prepared);
    if (rc != 0) return rc;
    if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
    // The caller can start recording after prepare. Finish the private copy
    // before returning the handle, without binding or inspecting a caller stream.
    if constexpr (PLATFORM_SUPPORTS_HBG_DEVICE_SNAPSHOT) {
        if (prepared.kernel_args.has_execution_image()) {
            auto stopped = +[](void *ctx) -> bool {
                return !static_cast<const DeviceRunnerBase *>(ctx)->can_accept_run();
            };
            rc = prepared.kernel_args.prepare_device_snapshot(
                [this](void *target, const void *source, size_t bytes, bool &pending) -> int {
                    if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
                    auto stream = kernel_exec_state_.hidden_stream(KernelStreamKind::Aicpu);
                    if (!stream) return PTO_RUNTIME_ERR_INVALID_STATE;
                    return initialize_private_storage(
                        stream, target, source, bytes, timeout_config_.stream_sync_timeout_ms, pending
                    );
                },
                stopped, this
            );
            if (rc != 0) {
                if (requires_device_reset(rc)) note_device_unusable(rc);
                return rc;
            }
        }
    }
    const uint32_t features = prepared.dfx.device_features(!dep_gen_host_graph_active());
    if (features == 0) return 0;
    // Validate the caller's prefix before opening any collector window. The
    // recording and its execution directories remain lazy through capture.
    std::error_code ec;
    std::filesystem::create_directories(prepared.dfx.output_prefix, ec);
    if (ec) {
        LOG_ERROR("DFX: cannot open %s: %s", prepared.dfx.output_prefix.c_str(), ec.message().c_str());
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    std::lock_guard<std::mutex> lock(native_run_mu_);
    if (active_native_run_count_ != 0 || prepared.diagnostic_window_open) return PTO_RUNTIME_ERR_INVALID_STATE;
    auto &args = prepared.kernel_args.args;
    rc = prepare_collector_storage(*prepared.runtime, prepared);
    if (rc != 0) return rc;
    rc = bind_dfx_execution(args, features);
    if (rc != 0) return rc;
    const uint64_t key = args.dfx_recording_key;
    if (scope_stats_collector_.recorded_window_open(key) || pmu_collector_.recorded_window_open(key) ||
        chip_swimlane_collector_.recorded_window_open(key) || dump_collector_.recorded_window_open(key))
        return PTO_RUNTIME_ERR_INVALID_STATE;

    uint32_t opened = 0;
    const auto chip = dfx_feature_bit(DfxExecutionFeature::ChipSwimlane);
    const auto dump = dfx_feature_bit(DfxExecutionFeature::ArgsDump);
    const auto pmu = dfx_feature_bit(DfxExecutionFeature::Pmu);
    const auto scope = dfx_feature_bit(DfxExecutionFeature::ScopeStats);
    RAIIScopeGuard rollback_window([&] {
        if (opened & chip) chip_swimlane_collector_.abandon_run(key);
        if (opened & scope) scope_stats_collector_.abandon_run(key);
        if (opened & dump) dump_collector_.abandon_run(key);
        if (opened & pmu) {
            pmu_collector_.abandon_run(key);
            pmu_lease_.release(key);
        }
    });
    if (prepared.dfx.chip_swimlane_enabled()) {
        ChipSwimlaneCollector::RunExport metadata;
        metadata.output_prefix = prepared.dfx.output_prefix;
        metadata.level = prepared.dfx.chip_swimlane_level;
        metadata.device_execution_ends = true;
        metadata.artifact_identity = prepared.artifact_identity;
        metadata.num_aicore = prepared.num_aicore;
        if (prepared.num_aicore < 0 || prepared.num_aicore > PLATFORM_MAX_CORES) return PTO_RUNTIME_ERR_INVALID_STATE;
        std::vector<CoreType> core_types(static_cast<size_t>(prepared.num_aicore));
        for (int core = 0; core < prepared.num_aicore; ++core)
            core_types[static_cast<size_t>(core)] = prepared.runtime->core_type_rule(core);
        const auto &host = host_phase_runs_[prepared.pipeline_slot];
        metadata.host_orchestrated = host.host_orchestrated;
        if (host.records.finished()) {
            metadata.host_phase_records_present = true;
            metadata.host_phase_submitted_tasks = host.records.submitted_tasks();
            metadata.host_phase_total_records = host.records.total_records();
            metadata.host_phase_dropped_records = host.records.dropped_records();
        }
        if (metadata.level == ChipSwimlaneLevel::ORCH_PHASES && !metadata.host_orchestrated)
            metadata.num_orch_phase_threads = 1;  // A3 device orchestration publishes one phase pool.
        chip_swimlane_collector_.start([this](std::function<void()> function) {
            return create_thread(std::move(function));
        });
        opened |= chip;
        auto refusal = simpler::dfx::runs::AdmissionRefusal::None;
        if (!chip_swimlane_collector_.begin_recorded_window(
                key, metadata, core_types.data(), prepared.num_aicore,
                host.records.finished() ? &host.records : nullptr, &refusal, prepared.dfx.output
            ))
            return refusal == simpler::dfx::runs::AdmissionRefusal::Capacity ?
                       SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL :
                       PTO_RUNTIME_ERR_INTERNAL;
        prepared.kernel_args.args.chip_swimlane_run_terminal_bank = 0;
        prepared.kernel_args.args.enable_profiling_flag |= SIMPLER_DFX_FLAG_SWIMLANE_RECORDED_WINDOW;
    }
    if (prepared.dfx.dump_args_enabled()) {
        opened |= dump;
        dump_collector_.start([this](std::function<void()> function) {
            return create_thread(std::move(function));
        });
        if (!dump_collector_.begin_recorded_window(
                key, prepared.dfx.output_prefix, prepared.dfx.dump_args_level, prepared.dfx.output
            ))
            return SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL;
        prepared.kernel_args.args.args_dump_run_terminal_bank = 0;
    }
    if (prepared.dfx.pmu_enabled) {
        pmu_collector_.start([this](std::function<void()> function) {
            return create_thread(std::move(function));
        });
        (void)pmu_lease_.acquire(device_id(), key);
        opened |= pmu;
        if (!pmu_collector_.begin_recorded_window(
                key, (std::filesystem::path(prepared.dfx.output_prefix) / "pmu.csv").string(),
                prepared.dfx.pmu_event_type, pmu_lease_.state_name(), prepared.dfx.output
            ))
            return SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL;
        prepared.kernel_args.args.pmu_run_terminal_bank = 0;
    }
    if (prepared.dfx.scope_stats_enabled) {
        opened |= scope;
        scope_stats_collector_.start([this](std::function<void()> function) {
            return create_thread(std::move(function));
        });
        if (!scope_stats_collector_.begin_recorded_window(
                key, prepared.dfx.output_prefix, prepared.scope_stats_capacity, prepared.dfx.output
            ))
            return SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL;
        // Replay overwrites terminal counters; none can certify a window total.
        prepared.kernel_args.args.scope_stats_run_terminal_bank = 0;
    }
    const auto publish = [this](DfxExecutionFeature feature, const DfxExecutionEndRecord &end) {
        switch (feature) {
        case DfxExecutionFeature::ChipSwimlane:
            return chip_swimlane_collector_.publish_execution(end);
        case DfxExecutionFeature::ArgsDump:
            return dump_collector_.publish_execution(end);
        case DfxExecutionFeature::Pmu:
            return pmu_collector_.publish_execution(end);
        case DfxExecutionFeature::ScopeStats:
            return scope_stats_collector_.publish_execution(end);
        default:
            return simpler::dfx::PublishResult::Failed;
        }
    };
    if (!dfx_execution_.open_live(key, features, publish)) return PTO_RUNTIME_ERR_INTERNAL;
    if (opened & chip) chip_swimlane_collector_.bind_frequency();
    rollback_window.dismiss();
    prepared.caller_dfx_open = opened;
    prepared.diagnostic_window_open = true;
    return 0;
}

int DeviceRunnerBase::reclaim_caller_backing(PreparedExecution &prepared) {
    if (prepared.prepared_use) {
        const auto &resources = prepared.prepared_use->resources();
        // Preserve allocation identities across a failed free, after dropping the live leases.
        auto &backing = prepared.closing_backing;
        backing.reserve(resources->backing_.size() + 1);
        backing.assign(resources->backing_.begin(), resources->backing_.end());
        if (resources->temporary_ && resources->temporary_->backing)
            backing.emplace_back(resources->temporary_->backing);
        prepared.closing_callable = resources->callable_;
        prepared.prepared_use.reset();
    }
    if (!can_accept_run()) return PTO_RUNTIME_ERR_INTERNAL;
    const int rc = reclaim_prepared_storage();
    if (rc != 0) return rc;
    if (!can_accept_run()) return PTO_RUNTIME_ERR_INTERNAL;
    const int ws_rc = workspace_.release_prepared_backing(prepared.closing_backing);
    if (requires_device_reset(ws_rc)) note_device_unusable(ws_rc);
    return ws_rc;
}

int DeviceRunnerBase::close_caller_diagnostics(const void *owner, PreparedExecution &prepared) {
    if (!prepared.diagnostic_window_open) return prepared.caller_dfx_error;
    std::lock_guard<std::mutex> lock(native_run_mu_);
    for (size_t index = 0; index < active_native_run_count_; ++index) {
        if (active_native_runs_[index].owner != owner) return PTO_RUNTIME_ERR_INVALID_STATE;
    }
    const uint64_t key = prepared.kernel_args.args.dfx_recording_key;
    if (!prepared.dfx_execution_sealed) {
        bool complete = false;
        if (!dfx_execution_.seal_live(key, timeout_config_.stream_sync_timeout_ms, complete))
            return PTO_RUNTIME_ERR_INTERNAL;
        prepared.dfx_execution_sealed = true;
        if (!complete) {
            LOG_ERROR("DFX replay completion is incomplete: %s", dfx_execution_.error());
            prepared.caller_dfx_error = PTO_RUNTIME_ERR_INTERNAL;
        }
    }
    int rc = 0;
    const auto close = [&](DfxExecutionFeature feature, auto &&close_feature) {
        const uint32_t bit = dfx_feature_bit(feature);
        if ((prepared.caller_dfx_open & bit) == 0) return;
        int feature_rc = PTO_RUNTIME_ERR_INTERNAL;
        try {
            feature_rc = close_feature();
        } catch (...) {}
        if (feature_rc == 0) prepared.caller_dfx_open &= ~bit;
        else if (rc == 0) rc = feature_rc;
    };
    close(DfxExecutionFeature::ChipSwimlane, [&] {
        return chip_swimlane_collector_.close_recorded_window(key, timeout_config_.stream_sync_timeout_ms) ?
                   0 :
                   PTO_RUNTIME_ERR_INTERNAL;
    });
    close(DfxExecutionFeature::ArgsDump, [&] {
        return dump_collector_.close_execution_window(key);
    });
    close(DfxExecutionFeature::Pmu, [&] {
        const int pmu_rc = pmu_collector_.close_execution_window(key);
        if (pmu_rc == 0) pmu_lease_.release(key);
        return pmu_rc;
    });
    close(DfxExecutionFeature::ScopeStats, [&] {
        return scope_stats_collector_.close_execution_window(key);
    });
    prepared.diagnostic_window_open = prepared.caller_dfx_open != 0;
    return rc != 0 ? rc : prepared.caller_dfx_error;
}

void DeviceRunnerBase::note_workspace_run_fact(const WorkspaceManager::Run &run, WorkspaceManager::RunFact fact) {
    workspace_.note_run_fact(run, fact);
}

void DeviceRunnerBase::note_prepared_run_fact(
    const std::shared_ptr<PreparedRunUse> &use, WorkspaceManager::RunFact fact
) {
    if (!use) return;
    std::lock_guard<std::mutex> storage_lock(prepared_storage_mutex_);
    use->note(fact);
    release_settled_use_locked(use);
}

void DeviceRunnerBase::note_prepared_waits_consumed(const std::shared_ptr<PreparedRunUse> &use) {
    if (!use) return;
    std::lock_guard<std::mutex> storage_lock(prepared_storage_mutex_);
    use->note_waits_consumed();
    release_settled_use_locked(use);
}

void DeviceRunnerBase::release_settled_use_locked(const std::shared_ptr<PreparedRunUse> &use) {
    if (!use->obligations_ended()) return;
    const auto it = std::find(prepared_uses_.begin(), prepared_uses_.end(), use);
    if (it != prepared_uses_.end()) prepared_uses_.erase(it);
}

bool DeviceRunnerBase::prepared_storage_in_use() const {
    std::lock_guard<std::mutex> storage_lock(prepared_storage_mutex_);
    if (!prepared_uses_.empty() || has_live_prepared_owners_locked()) return true;
    return std::any_of(host_transfer_staging_.begin(), host_transfer_staging_.end(), [](const auto &staging) {
        return staging.checked_out && staging.checked_out->load(std::memory_order_acquire);
    });
}

bool DeviceRunnerBase::has_live_prepared_owners_locked() const {
    return std::any_of(prepared_resource_owners_.begin(), prepared_resource_owners_.end(), [](const auto &owner) {
        return !owner.expired();
    });
}

bool DeviceRunnerBase::prepared_resources_can_abandon() const {
    return execution_mode_latch_.latched_mode() == SIMPLER_MODE_PROGRAM && terminal_reset_confirmed();
}

int DeviceRunnerBase::reclaim_prepared_storage(simpler::DeviceReleaseOutcome *outcome_out) {
    if (!can_accept_run()) return 0;
    simpler::DeviceReleaseOutcome outcome;
    auto finish = [&]() {
        if (outcome_out != nullptr) (void)outcome_out->merge(outcome);
        return outcome.error_or_reset();
    };
    const int stream_rc = reclaim_execution_streams();
    if (stream_rc != 0) {
        (void)outcome.record(stream_rc);
        if (requires_device_reset(stream_rc)) note_device_unusable(stream_rc);
        return finish();
    }
    std::lock_guard<std::mutex> storage_lock(prepared_storage_mutex_);
    // Re-check after taking the lock so a concurrent thread that observed a
    // device-reset fault under this lock prevents any follow-up RTS frees.
    if (!can_accept_run()) return 0;
    // A cache's publication still protects its address. Once no preparation
    // retains it, remove the additional lease so ordinary idle trimming works.
    for (auto &storage : temporary_storage_)
        if (storage->run_leases.load(std::memory_order_relaxed) == 0) storage->backing.reset();
    for (auto it = retired_temporary_storage_.begin(); it != retired_temporary_storage_.end();) {
        if (!can_accept_run()) return finish();
        if ((*it)->run_leases.load(std::memory_order_relaxed) != 0) {
            ++it;
            continue;
        }
        const int rc = (*it)->release(workspace_, [this](void *ptr) -> int {
            const int unmap_rc = drop_child_memory_host_view(ptr);
            if (unmap_rc != 0) return unmap_rc;
            if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
            return mem_alloc_.free(ptr);
        });
        if (rc != 0) {
            ++it;
            if (!outcome.record(rc)) {
                note_device_unusable(rc);
                return finish();
            }
        } else it = retired_temporary_storage_.erase(it);
    }
    for (auto it = retired_submission_storage_.begin(); it != retired_submission_storage_.end();) {
        if (!can_accept_run()) return finish();
        if (it->use_count() > 1) {
            ++it;
            continue;
        }
        const int rc = release_submission_storage(**it, false, &outcome);
        if (rc != 0) {
            ++it;
            if (outcome.has_reset()) {
                note_device_unusable(outcome.reset_error);
                return finish();
            }
        } else {
            it = retired_submission_storage_.erase(it);
        }
    }
    for (auto it = retired_prepared_schedulers_.begin(); it != retired_prepared_schedulers_.end();) {
        if (!can_accept_run()) return finish();
        if (it->use_count() > 1) {
            ++it;
            continue;
        }
        auto stopped = [](void *ctx) -> bool {
            return !static_cast<DeviceRunnerBase *>(ctx)->can_accept_run();
        };
        int sched_first = 0;
        const int rc = (*it)->release_preserving_failure(
            [this](void *ptr) {
                return mem_alloc_.free(ptr);
            },
            [](int err) noexcept {
                return requires_device_reset(err);
            },
            &sched_first, stopped, this, PTO_RUNTIME_ERR_INVALID_STATE
        );
        if (sched_first != 0) (void)outcome.record(sched_first);
        if (rc != 0) {
            ++it;
            if (!outcome.record(rc)) {
                note_device_unusable(rc);
                return finish();
            }
        } else if (!can_accept_run()) {
            return finish();
        } else {
            it = retired_prepared_schedulers_.erase(it);
        }
    }
    if (!can_accept_run()) return finish();
    // Match retired_submission_storage_ and c_api_shared.cpp's reclaim contract:
    // keep failed pinned frees retained for retry and report first_error rather
    // than silently dropping an unfreed host-DMA allocation on later prepares.
    (void)reclaim_pinned_host_storage_locked(/*include_active_slots=*/false, &outcome);
    if (outcome.has_reset() || !can_accept_run()) return finish();
    for (auto it = retired_prepared_regions_.begin(); it != retired_prepared_regions_.end();) {
        if (!can_accept_run()) return finish();
        if (it->in_use()) {
            ++it;
            continue;
        }
        const int rc = it->reclaim(workspace_);
        it = retired_prepared_regions_.erase(it);
        if (rc != 0 && !outcome.record(rc)) {
            note_device_unusable(rc);
            return finish();
        }
    }
    if (!can_accept_run()) return finish();
    if (heap_pool_) {
        auto stopped = +[](void *ctx) -> bool {
            return !static_cast<const DeviceRunnerBase *>(ctx)->can_accept_run();
        };
        heap_pool_->reclaim_retired(&outcome, stopped, this);
        if (outcome.has_reset()) {
            note_device_unusable(outcome.reset_error);
            return finish();
        }
    }
    return finish();
}

std::shared_ptr<PreparedSubmissionStorage> DeviceRunnerBase::make_submission_storage() {
    auto storage = std::make_shared<PreparedSubmissionStorage>();
    storage->fence = std::make_unique<RunCompletionFence>(make_acl_event_ops());
    storage->caller_order = std::make_unique<RunCallerOrder>(
        make_acl_event_ops(),
        [](void *stream, void *event) {
            return static_cast<int>(aclrtStreamWaitEvent(stream, event));
        },
        [](void *stream, int timeout) {
            return static_cast<int>(aclrtSynchronizeStreamWithTimeout(stream, timeout));
        }
    );
    return storage;
}

int DeviceRunnerBase::prepare_run_storage(uint32_t slot, bool caller_owned) {
    std::shared_ptr<PreparedSubmissionStorage> backing;
    {
        std::lock_guard<std::mutex> lock(prepared_storage_mutex_);
        if (slot >= submission_storage_.size()) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        scheduler_state_storage_[slot].sample = {};
        scheduler_state_storage_[slot].execution.device.reset();
        scheduler_state_storage_[slot].profiling.device.reset();
        auto &current = submission_storage_[slot];
        if (current.use_count() != 1) {
            auto next =
                spare_submission_storage_.empty() ? make_submission_storage() : spare_submission_storage_.back();
            retired_submission_storage_.push_back(current);
            current = std::move(next);
            if (!spare_submission_storage_.empty()) spare_submission_storage_.pop_back();
        }
        backing = current;
    }
    auto &args = backing->args;
    if (!execution_mode_latch().is_kernel()) return 0;
    // Eager reservation initializes cold workers. A pending private clear or
    // snapshot upload must finish before either path can reuse the storage.
    if (!args.private_initialization_pending && (args.workers_initialized || !caller_owned)) return 0;
    if (args.shared_state == nullptr) {
        int alloc_rc = 0;
        auto *allocated = static_cast<RuntimeSharedState *>(mem_alloc_.alloc(sizeof(RuntimeSharedState), &alloc_rc));
        if (requires_device_reset(alloc_rc)) {
            note_device_unusable(alloc_rc);
            return alloc_rc;
        }
        if (alloc_rc != 0) {
            if (allocated != nullptr && can_accept_run()) {
                const int free_rc = mem_alloc_.free(allocated);
                if (requires_device_reset(free_rc)) {
                    note_device_unusable(free_rc);
                    return free_rc;
                }
            }
            return alloc_rc;
        }
        if (allocated == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
        args.shared_state = allocated;
        args.shared_state_generation = next_shared_state_generation();
    }
    // Initialize once on the registration stream. This allocation's first use
    // can occur long after context initialization, while prior runs still own
    // every preallocated generation. AICPU owns the teardown gates beyond this prefix.
    auto stream = kernel_exec_state_.hidden_stream(KernelStreamKind::Aicpu);
    const int rc = initialize_private_storage(
        stream, args.shared_state, nullptr, offsetof(RuntimeSharedState, teardown_gates),
        timeout_config_.stream_sync_timeout_ms, args.private_initialization_pending
    );
    if (rc == 0) args.workers_initialized = true;
    else if (requires_device_reset(rc)) note_device_unusable(rc);
    return rc;
}

int DeviceRunnerBase::release_submission_storage(
    PreparedSubmissionStorage &storage, bool abandon, simpler::DeviceReleaseOutcome *outcome_out
) {
    if (!abandon && storage.args.private_initialization_pending) {
        if (!can_accept_run()) {
            if (outcome_out != nullptr) (void)outcome_out->record(PTO_RUNTIME_ERR_INVALID_STATE);
            return PTO_RUNTIME_ERR_INVALID_STATE;
        }
        const int rc = initialize_private_storage(
            kernel_exec_state_.hidden_stream(KernelStreamKind::Aicpu), storage.args.shared_state, nullptr,
            offsetof(RuntimeSharedState, teardown_gates), timeout_config_.stream_sync_timeout_ms,
            storage.args.private_initialization_pending
        );
        if (rc != 0) {
            if (outcome_out != nullptr) (void)outcome_out->record(rc);
            if (requires_device_reset(rc)) note_device_unusable(rc);
            return rc;
        }
    }
    if (abandon) {
        storage.caller_order->abandon();
        storage.fence->abandon();
        abandon_slot_persistent_args(storage.args);
        storage.device_wall = nullptr;
        return 0;
    }
    // Event owners refuse outstanding waits. Do not drop their backing if that
    // proof or a destroy fails; retry the same instance on the same context.
    simpler::DeviceReleaseOutcome local;
    auto finish = [&]() {
        if (outcome_out != nullptr) (void)outcome_out->merge(local);
        return local.error_or_reset();
    };
    auto stopped = [](void *ctx) -> bool {
        return !static_cast<DeviceRunnerBase *>(ctx)->can_accept_run();
    };
    auto stop_if_poisoned = [&]() -> std::optional<int> {
        if (can_accept_run()) return std::nullopt;
        const int err = finish();
        return err != 0 ? err : PTO_RUNTIME_ERR_INVALID_STATE;
    };
    if (auto err = stop_if_poisoned()) return *err;
    int rc = storage.caller_order->release(&local, stopped, this);
    if (rc != 0) {
        (void)local.record(rc);
        if (local.has_reset()) note_device_unusable(local.reset_error);
        return finish();
    }
    if (auto err = stop_if_poisoned()) return *err;
    rc = storage.fence->release(&local, stopped, this);
    if (rc != 0) {
        (void)local.record(rc);
        if (local.has_reset()) note_device_unusable(local.reset_error);
        return finish();
    }
    if (auto err = stop_if_poisoned()) return *err;
    rc = release_slot_persistent_args(storage.args, mem_alloc_, &local, stopped, this);
    if (rc != 0) (void)local.record(rc);
    if (local.has_reset()) {
        note_device_unusable(local.reset_error);
        return finish();
    }
    if (auto err = stop_if_poisoned()) return *err;
    for (void **ptr : {&storage.device_wall}) {
        if (*ptr == nullptr) continue;
        if (auto err = stop_if_poisoned()) return *err;
        const int free_rc = mem_alloc_.free(*ptr);
        if (free_rc == 0) *ptr = nullptr;
        else if (!local.record(free_rc)) {
            note_device_unusable(free_rc);
            return finish();
        }
    }
    return finish();
}

int DeviceRunnerBase::prepare_submission_resources(const PreparedExecution &prepared) {
    // Binary registration and these events belong to Simpler. Borrowed context
    // identity is validated; caller-stream binding belongs to the launch owner.
    if (prepared.pipeline_slot >= submission_storage_.size()) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    int rc = validate_current_context();
    if (rc != 0) return rc;
    rc = ensure_aicore_binary_registered();
    if (rc != 0) return rc;
    return prepare_submission_slot_resources(prepared.pipeline_slot);
}

int DeviceRunnerBase::prepare_submission_slot_resources(uint32_t slot) {
    int rc = run_fence(slot).prepare_resources();
    if (rc != 0) return rc;
    return submission_storage_[slot]->caller_order->prepare_resources();
}

int DeviceRunnerBase::arm_run_fence(const PreparedExecution &prepared) {
    int rc = run_fence(prepared.pipeline_slot).arm(prepared.identity);
    if (rc != 0) {
        LOG_ERROR("arm_run_fence: slot %u could not take a completion fence: %d", prepared.pipeline_slot, rc);
    }
    if (rc == 0) {
        rc = submission_storage_[prepared.pipeline_slot]->caller_order->arm(
            prepared.identity, prepared.caller_stream, prepared.streams.aicpu, prepared.streams.aicore
        );
    }
    return rc;
}

int DeviceRunnerBase::record_run_boundary(
    const PreparedExecution &prepared, RunCompletionFence::StreamRole role, int32_t known_stream_id, bool whole_operator
) {
    const rtStream_t stream =
        role == RunCompletionFence::StreamRole::Aicpu ? prepared.streams.aicpu : prepared.streams.aicore;
    RunCompletionFence &fence = run_fence(prepared.pipeline_slot);
    // The one point where this stream is certainly live and certainly carrying a
    // run, so it is where its driver id is captured for the fault channel's
    // filter. A number survives both the stream's replacement and the device
    // reset that would invalidate the handle; asking the handle later does not.
    {
        if (known_stream_id >= 0 ||
            aclrtStreamGetId(static_cast<aclrtStream>(stream), &known_stream_id) == ACL_SUCCESS) {
            auto *slot = prepared.stream_owner ? prepared.stream_owner->identity_slot(stream) : nullptr;
            run_stream_ids_.note(known_stream_id, slot);
        } else {
            // A stream this run submits on whose id is unknown. Skipping it
            // silently would leave the history claiming to be whole while
            // missing exactly the entry a later notice on this stream would
            // carry, and that notice would then read as another runner's.
            LOG_WARN(
                "aclrtStreamGetId failed for the %s stream of slot %u; the fault channel's stream history is "
                "incomplete from here, so an unmatched notice reads as undecided rather than as another runner's",
                stream_role_name(role), prepared.pipeline_slot
            );
            run_stream_ids_.note_unidentified_stream();
        }
    }
    // The submission is a fact the instant the device queue accepted it, and it
    // has to be recorded before anything that can still fail — otherwise a
    // failing record below would leave the run looking unsubmitted.
    fence.note_kernel_submitted(prepared.identity, role);
    int rc = fence.record(prepared.identity, role, stream, whole_operator && !prepared.caller_owns_submission);
    if (rc != 0) {
        LOG_ERROR(
            "record_run_boundary: %s boundary of slot %u was not recorded: %d; this run holds submitted work no "
            "fence covers",
            stream_role_name(role), prepared.pipeline_slot, rc
        );
    }
    return rc;
}

int DeviceRunnerBase::poll_stream_pair_execution(const ActiveExecution &active) {
    if (active.prepared == nullptr) return SIMPLER_NATIVE_RUN_POLL_ERROR;
    PreparedExecution &prepared = *active.prepared;
    // The pair still gates the query: it owns the try-lock against a concurrent
    // retirement, the per-owner submitter check, and that run's sticky terminal
    // result. Completion uses the run's bound handles, including the no-boundary
    // fallback inside poll_run_fence. A second run may have submitted on the
    // same pair; the named owner's result belongs only to this run.
    if (prepared.stream_owner == nullptr) return SIMPLER_NATIVE_RUN_POLL_ERROR;
    return prepared.stream_owner->poll(
        &prepared,
        [this, &prepared](void *, void *) {
            return poll_run_fence(prepared);
        },
        &active.stream_retirement
    );
}

int DeviceRunnerBase::poll_run_fence(PreparedExecution &prepared) {
    if (prepared.caller_stream != nullptr) {
        const auto completion = submission_storage_[prepared.pipeline_slot]->caller_order->poll(prepared.identity);
        if (completion == RunCompletionFence::Completion::Pending) return SIMPLER_NATIVE_RUN_POLL_NOT_READY;
        if (completion != RunCompletionFence::Completion::Complete) return SIMPLER_NATIVE_RUN_POLL_ERROR;
    }
    if (!prepared.streams.ready()) return SIMPLER_NATIVE_RUN_POLL_ERROR;
    const auto &streams = prepared.streams;
    const auto completion = run_fence(prepared.pipeline_slot).poll(prepared.identity);
    prepared.boundary_completion = completion;
    switch (completion) {
    case RunCompletionFence::Completion::Complete:
        // Own boundaries prove physical last use; explicit observation reads
        // the stream verdict independently.
        return SIMPLER_NATIVE_RUN_POLL_COMPLETE;
    case RunCompletionFence::Completion::Pending:
        return SIMPLER_NATIVE_RUN_POLL_NOT_READY;
    case RunCompletionFence::Completion::Unfenced:
        return query_stream_pair_nonblocking(streams.aicpu, streams.aicore);
    case RunCompletionFence::Completion::Error:
        break;
    }
    return SIMPLER_NATIVE_RUN_POLL_ERROR;
}

int DeviceRunnerBase::wait_execution_proofs(ActiveExecution &active) {
    return *advance_execution_proofs(active, false);
}

std::optional<int> DeviceRunnerBase::progress_execution_proofs(ActiveExecution &active) {
    return advance_execution_proofs(active, true);
}

std::optional<int> DeviceRunnerBase::advance_execution_proofs(ActiveExecution &active, bool cooperative) {
    if (active.prepared == nullptr) return PTO_RUNTIME_ERR_INVALID_STATE;
    PreparedExecution &prepared = *active.prepared;
    if (prepared.retirement_device_rc != 0) return prepared.retirement_device_rc;
    const int timeout_ms = timeout_config_.stream_sync_timeout_ms;
    if (!prepared.physical_complete) {
        using Completion = RunCompletionFence::Completion;
        auto &fence = run_fence(prepared.pipeline_slot);
        const auto rc = cooperative ?
                            fence.progress_wait(prepared.identity, timeout_ms, EventObservationBudget::Clock::now()) :
                            std::optional{fence.wait(prepared.identity, timeout_ms)};
        if (!rc) {
            prepared.boundary_completion = Completion::Pending;
            return std::nullopt;
        }
        if (*rc != 0) {
            prepared.boundary_completion = fence.fenced(prepared.identity) ? Completion::Error : Completion::Unfenced;
            prepared.first_observation_error.record(*rc, prepared.boundary_completion == Completion::Error);
            return *rc;
        }
        prepared.boundary_completion = Completion::Complete;
        prepared.physical_complete = true;
    }
    auto &caller_order = *submission_storage_[prepared.pipeline_slot]->caller_order;
    const std::optional<int> caller_rc =
        cooperative ?
            caller_order.progress_discharge(prepared.identity, timeout_ms, EventObservationBudget::Clock::now()) :
            std::optional<int>(caller_order.discharge(
                prepared.identity, timeout_ms, /*boundaries_complete=*/true,
                /*allow_stream_sync=*/active.progress == LaunchProgress::Partial
            ));
    if (!caller_rc || *caller_rc != 0) return caller_rc;
    const std::optional<int> wait_rc =
        cooperative ?
            queued_waits_->progress_discharge(prepared.identity, timeout_ms, EventObservationBudget::Clock::now()) :
            std::optional<int>(queued_waits_->discharge(prepared.identity, true, timeout_ms));
    if (!wait_rc || *wait_rc != 0) return wait_rc;
    if (queued_waits_->holds_reference_to(prepared.identity)) return PTO_RUNTIME_ERR_INTERNAL;
    return 0;
}

int DeviceRunnerBase::wait_run_fence(PreparedExecution &prepared) {
    if (!prepared.streams.ready()) return PTO_RUNTIME_ERR_INVALID_STATE;
    STRACE("chip.run.observe_completion");
    const bool cached_physical = prepared.physical_complete;
    trace_observation_start(prepared.identity, prepared.streams.aicpu, prepared.streams.aicore);
    // These are the actual handles selected for this call, not today's runner
    // pair. A late explicit observer deliberately has stream-wide scope.
    const int rc = sync_stream_pair(prepared.streams.aicpu, prepared.streams.aicore);
    if (rc == 0) prepared.physical_complete = true;
    // A nonzero stream result is not last-use proof. Preserve an independent
    // event proof already acquired by automatic progress, or query it now.
    bool polled = false;
    int poll_result = SIMPLER_NATIVE_RUN_POLL_NOT_READY;
    if (!prepared.physical_complete && prepared.resources_owned) {
        polled = true;
        poll_result = poll_run_fence(prepared);
        prepared.physical_complete = poll_result == SIMPLER_NATIVE_RUN_POLL_COMPLETE;
    }
    if (SIMPLER_HOST_STRACE && unified_log_host_span_enabled()) {
        trace_observation_return(
            prepared.identity, rc, cached_physical, prepared.physical_complete, polled, poll_result,
            prepared.boundary_completion
        );
    }
    if (rc != 0)
        (void)read_device_run_result(prepared.kernel_args.run_result, /*failure_only=*/!prepared.physical_complete);
    return rc;
}

void DeviceRunnerBase::retire_run_fence(const PreparedExecution &prepared) noexcept {
    if (submission_storage_[prepared.pipeline_slot]->caller_order->retire(prepared.identity) != 0) {
        LOG_ERROR("retire_run_fence: caller still references slot %u", prepared.pipeline_slot);
        return;
    }
    if (run_fence(prepared.pipeline_slot).retire(prepared.identity) != 0) {
        LOG_ERROR(
            "retire_run_fence: slot %u keeps its fence — a queued cross-run wait still names a boundary of it",
            prepared.pipeline_slot
        );
    }
}

size_t DeviceRunnerBase::queued_boundary_wait_count() const { return queued_waits_->live_count(); }

int DeviceRunnerBase::predecessor_boundary_unfired(const NativeRunJoin &join, bool *unfired) const {
    if (unfired == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
    *unfired = false;
    const uint32_t slot = join.predecessor_identity.pipeline_slot;
    if (join.predecessor_owner == nullptr || slot >= granted_run_resource_sets_) return PTO_RUNTIME_ERR_INTERNAL;
    bool complete = false;
    const int rc = submission_storage_[slot]->fence->query_boundary(
        join.predecessor_identity, RunCompletionFence::StreamRole::Aicpu, &complete
    );
    if (rc != 0) return rc;
    *unfired = !complete;
    return 0;
}

DeviceRunnerBase::JoinedLaunchRecord
DeviceRunnerBase::note_joined_launch(const NativeRunJoin &join, const NativeRunIdentity &successor) {
    JoinedLaunchRecord record;
    record.successor = successor;
    record.predecessor = join.predecessor_identity;
    bool unfired = false;
    record.query_rc = predecessor_boundary_unfired(join, &unfired);
    record.observed = record.query_rc == 0;
    record.predecessor_unfired = record.observed && unfired;
    // A query that could not answer is an anomaly an operator wants to see
    // without parsing the trace: the successor is correctly ordered either way,
    // but nothing is known about when. The favourable case is not a warning and
    // is carried by the span the caller emits.
    if (!record.observed) {
        LOG_WARN(
            "joined launch: the identified predecessor's whole-operator boundary could not be read: %d "
            "(successor_slot=%u predecessor_slot=%u)",
            record.query_rc, successor.pipeline_slot, join.predecessor_identity.pipeline_slot
        );
    }
    return record;
}

int DeviceRunnerBase::open_own_boundary_wait(const PreparedExecution &prepared, void **core_done_out) {
    if (prepared.caller_owns_submission) {
        *core_done_out =
            run_fence(prepared.pipeline_slot).boundary_event(prepared.identity, RunCompletionFence::StreamRole::Aicore);
        return *core_done_out == nullptr ? PTO_RUNTIME_ERR_INVALID_STATE : 0;
    }

    int rc = queued_waits_->open(
        QueuedStreamWaits::Shape::Own, prepared.identity, prepared.identity, run_fence(prepared.pipeline_slot),
        RunCompletionFence::StreamRole::Aicore, RunCompletionFence::StreamRole::Aicpu, core_done_out
    );
    if (rc != 0) {
        LOG_ERROR(
            "open_own_boundary_wait: slot %u cannot reference its own AICore boundary: %d", prepared.pipeline_slot, rc
        );
    }
    return rc;
}

int DeviceRunnerBase::open_cross_run_wait(const PreparedExecution &prepared, void **predecessor_boundary_out) {
    const NativeRunJoin &join = prepared.join;
    if (join.predecessor_owner == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
    const uint32_t predecessor_slot = join.predecessor_identity.pipeline_slot;
    if (predecessor_slot >= granted_run_resource_sets_ || predecessor_slot == prepared.pipeline_slot) {
        LOG_ERROR(
            "open_cross_run_wait: slot %u was joined to slot %u, which is not another live pipeline slot",
            prepared.pipeline_slot, predecessor_slot
        );
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (!has_whole_operator_boundary(join.predecessor_identity)) {
        LOG_ERROR(
            "open_cross_run_wait: slot %u was joined to slot %u, whose boundary does not cover its whole operator",
            prepared.pipeline_slot, predecessor_slot
        );
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    int rc = queued_waits_->open(
        QueuedStreamWaits::Shape::CrossRun, prepared.identity, join.predecessor_identity, run_fence(predecessor_slot),
        RunCompletionFence::StreamRole::Aicpu, RunCompletionFence::StreamRole::Aicpu, predecessor_boundary_out
    );
    if (rc != 0) {
        LOG_ERROR(
            "open_cross_run_wait: slot %u cannot reference the whole-operator boundary of slot %u: %d",
            prepared.pipeline_slot, predecessor_slot, rc
        );
    }
    return rc;
}

bool DeviceRunnerBase::has_whole_operator_boundary(const NativeRunIdentity &identity) const {
    return identity.pipeline_slot < submission_storage_.size() &&
           submission_storage_[identity.pipeline_slot]->fence->covers_operator(identity);
}

int DeviceRunnerBase::commit_boundary_wait(QueuedStreamWaits::Shape shape, const PreparedExecution &prepared) {
    int rc = queued_waits_->commit(shape, prepared.identity);
    if (rc != 0) {
        LOG_ERROR("commit_boundary_wait: slot %u could not commit its queued wait: %d", prepared.pipeline_slot, rc);
    }
    return rc;
}

int DeviceRunnerBase::revoke_boundary_wait(QueuedStreamWaits::Shape shape, const PreparedExecution &prepared) {
    int rc = queued_waits_->revoke(shape, prepared.identity);
    if (rc != 0) {
        LOG_ERROR("revoke_boundary_wait: slot %u could not drop its reservation: %d", prepared.pipeline_slot, rc);
    }
    return rc;
}

int DeviceRunnerBase::record_cross_run_proof(const PreparedExecution &prepared, rtStream_t waiter_stream) {
    int rc = queued_waits_->record_proof(prepared.identity, static_cast<void *>(waiter_stream));
    if (rc != 0) {
        LOG_ERROR(
            "record_cross_run_proof: slot %u queued its cross-run wait but could not record the event that proves "
            "the wait consumed: %d; the reference now needs a quiescence proof to retire",
            prepared.pipeline_slot, rc
        );
    }
    return rc;
}

int DeviceRunnerBase::poll_boundary_waits(const PreparedExecution &prepared) {
    const int caller_rc =
        submission_storage_[prepared.pipeline_slot]->caller_order->poll_discharge(prepared.identity, true);
    if (caller_rc != SIMPLER_NATIVE_RUN_POLL_COMPLETE) return caller_rc;
    const int rc = queued_waits_->discharge(prepared.identity, true, 0, false);
    if (rc != 0) return SIMPLER_NATIVE_RUN_POLL_ERROR;
    if (queued_waits_->holds_reference_to(prepared.identity)) return SIMPLER_NATIVE_RUN_POLL_NOT_READY;
    note_prepared_waits_consumed(prepared.prepared_use);
    return SIMPLER_NATIVE_RUN_POLL_COMPLETE;
}

int DeviceRunnerBase::discharge_boundary_waits(const PreparedExecution &prepared, bool boundaries_complete) {
    auto &caller_order = *submission_storage_[prepared.pipeline_slot]->caller_order;
    // An unfenced launch can reach this point with complete boundaries
    // only through a successful stream drain. On A3 it covered the caller too.
    const bool caller_drained = boundaries_complete && prepared.physical_complete &&
                                prepared.boundary_completion == RunCompletionFence::Completion::Unfenced &&
                                prepared.caller_stream && prepared.caller_stream == prepared.streams.aicpu;
    const int caller_rc =
        caller_drained ?
            caller_order.confirm_caller_drained(prepared.identity) :
            caller_order.discharge(prepared.identity, timeout_config_.stream_sync_timeout_ms, boundaries_complete);
    if (caller_rc != 0) {
        note_recover_device_or_mark_unusable(caller_rc);
        return caller_rc;
    }
    // The ladder and its return-code precedence live in the helper; what this
    // supplies is the two device-facing steps. Its non-zero return is a failure
    // to report; on the one branch where a wait may still name an event of this
    // run it has already asked for admission to stop and the reference to stay
    // retained, so a caller must not poison again on the strength of the code
    // alone.
    const QueuedWaitDischargeOps ops{
        [this, &prepared]() -> int {
            // This covers the owner's bound pair. A CPU cross-run wait without
            // its own proof can remain retained on another caller stream.
            LOG_WARN(
                "discharge_boundary_waits: slot %u still holds a queued wait on one of its boundaries; falling back "
                "to the bounded whole-stream synchronize",
                prepared.pipeline_slot
            );
            if (!prepared.streams.ready()) return PTO_RUNTIME_ERR_INVALID_STATE;
            return sync_stream_pair(prepared.streams.aicpu, prepared.streams.aicore);
        },
        [this, &prepared](int rc) {
            // No proof was obtained, so a queued wait may still name an event of this
            // run. Nothing may be released against it: the reference stays held and
            // the runner stops admitting runs. Whether the resource ever becomes
            // safe to release is settled elsewhere, by a later consumption proof or
            // a confirmed teardown or reset — not here.
            LOG_ERROR(
                "discharge_boundary_waits: slot %u could not prove its queued waits consumed; admission stops and the "
                "event stays retained (%d) rather than being released while the device may still name it",
                prepared.pipeline_slot, rc
            );
            note_recover_device_or_mark_unusable(rc);
        },
    };
    const int rc = discharge_queued_waits(
        *queued_waits_, prepared.identity, boundaries_complete, timeout_config_.stream_sync_timeout_ms, ops
    );
    if (rc == 0) note_prepared_waits_consumed(prepared.prepared_use);
    return rc;
}

void DeviceRunnerBase::discharge_boundary_waits_noexcept(
    const PreparedExecution &prepared, bool boundaries_complete
) noexcept {
    try {
        (void)discharge_boundary_waits(prepared, boundaries_complete);
    } catch (...) {
        LOG_ERROR("discharge_boundary_waits threw for slot %u", prepared.pipeline_slot);
        note_recover_device_or_mark_unusable(PTO_RUNTIME_ERR_INTERNAL);
    }
}

DeviceFaultMonitor *DeviceRunnerBase::fault_monitor_if_held() noexcept {
    if (!fault_monitor_held_) return nullptr;
    if (fault_monitor_pid_ != static_cast<long>(getpid())) {
        // Inherited across a fork. The reference belongs to the parent, and the
        // monitor has already reset itself for this process, so both the hold
        // and the read position are meaningless here: dropping them is what
        // stops this runner from releasing a reference it never took, and from
        // reading a stream that now starts behind its cursor.
        fault_monitor_held_ = false;
        fault_monitor_pid_ = -1;
        fault_notices_ = DeviceFaultNoticeCursor{};
        return nullptr;
    }
    return device_fault_monitor();
}

int DeviceRunnerBase::acquire_device_fault_monitor() {
    if (fault_monitor_if_held() != nullptr) return 0;
    DeviceFaultMonitor *monitor = device_fault_monitor();
    if (monitor == nullptr) {
        // Nobody bound the process's monitor into this module — a host runtime
        // opened directly rather than through a loader. There is nothing to
        // listen on, and nothing depends on this channel.
        return 0;
    }
    const int rc = monitor->acquire();
    if (rc != 0) {
        LOG_WARN("device fault monitor: could not install the process callback: %d", rc);
        return rc;
    }
    fault_monitor_held_ = true;
    fault_monitor_pid_ = static_cast<long>(getpid());
    // Whatever this process reported before this runner existed is not this
    // runner's to report, so start from where the stream already stands.
    fault_notices_.skip_to_current(*monitor);
    return 0;
}

void DeviceRunnerBase::release_device_fault_monitor() noexcept {
    DeviceFaultMonitor *monitor = fault_monitor_if_held();
    if (monitor == nullptr) return;
    fault_monitor_held_ = false;
    fault_monitor_pid_ = -1;
    monitor->release();
}

int DeviceRunnerBase::retire_device_generation_after_confirmed_reset() noexcept {
    // `fault_monitor_if_held()` answering null is not a reason to skip the local
    // retirement — see `retire_after_confirmed_device_reset`, which keeps that
    // half unconditional.
    const DeviceGenerationRetirement retirement =
        retire_after_confirmed_device_reset(device_health_, run_stream_ids_, fault_monitor_if_held(), fault_notices_);
    if (retirement.monitor_reinstalled && retirement.monitor_reinstall_rc != 0) {
        LOG_WARN("device fault monitor: re-install after device reset failed: %d", retirement.monitor_reinstall_rc);
    }
    if (retirement.cleared_suspicion) {
        LOG_WARN(
            "device %d: confirmed reset retired the suspect generation; fault notices reported before it are no "
            "longer this device's (generation is now %llu)",
            device_id_, static_cast<unsigned long long>(device_health_.generation())
        );
    }
    return retirement.monitor_reinstall_rc;
}

uint64_t DeviceRunnerBase::consume_device_fault_notices() noexcept {
    DeviceFaultMonitor *monitor = fault_monitor_if_held();
    if (monitor == nullptr) return 0;
    const uint32_t own_device = static_cast<uint32_t>(device_id_);

    uint64_t own = 0;
    const DeviceFaultNoticeCursor::Progress progress =
        fault_notices_.consume(*monitor, [&](const DeviceFaultNotice &notice) {
            // The notice's device id is logical, the same space this runner names
            // its own device in — measured with card 5 bound as logical 0 through
            // ASCEND_RT_VISIBLE_DEVICES, which reported device_id=0. So this
            // compares directly and must not translate through
            // acl_to_hal_device_id.
            //
            // Its stream id is matched against the ids this device's runs were
            // recorded on at launch, not against the handles live right now: this
            // runs at teardown, where a force reset may already have invalidated
            // those handles, and where a stream a run used may since have been
            // replaced.
            const bool my_device = notice.device_id == own_device;
            const auto attribution = record_device_fault_notice(
                device_health_, run_stream_ids_, my_device, notice.stream_id, notice.error_code
            );
            const char *scope = !my_device ? "; names another device in this process" :
                                attribution == RunStreamIdentities::Attribution::Mine ?
                                             "" :
                                attribution == RunStreamIdentities::Attribution::Undecided ?
                                             "; names a stream this runner cannot place — its identity history "
                                             "is incomplete, so attribution is undecided" :
                                             "; names a stream no run of this runner submitted on";
            LOG_ERROR(
                "device fault reported: device_id=%u stream_id=%u task_id=%u error_code=%u thread_id=%u "
                "(device-level; not attributed to any run%s)",
                notice.device_id, notice.stream_id, notice.task_id, notice.error_code, notice.thread_id, scope
            );
            if (attribution == RunStreamIdentities::Attribution::Mine) ++own;
        });
    // Counted process-wide: several devices can report into one ring, and it
    // reserves no share per device. An undelivered notice may have named a run
    // stream of this runner's and the channel cannot say, so it counts as
    // unattributable rather than as this device's — the same treatment a notice
    // naming another stream gets, for the same reason: acting on it refuses
    // healthy work on evidence that names nothing.
    if (progress.lost != 0) {
        LOG_ERROR(
            "device fault notices lost before the host read them: %llu overwritten in this process (ring holds %llu)",
            static_cast<unsigned long long>(progress.lost),
            static_cast<unsigned long long>(DeviceFaultMonitor::retained_notices())
        );
    }
    if (progress.newly_dropped != 0) {
        LOG_ERROR(
            "device fault notices dropped by the driver-thread reporter: %llu in this process",
            static_cast<unsigned long long>(progress.newly_dropped)
        );
    }
    device_health_.note_undelivered_notices(progress.lost, progress.newly_dropped);
    if (own == 0) return own;

    // A matched notice refuses future admission, and nothing more. `accepts_new_run`
    // reads the suspicion this recorded; no drain, reset or recovery starts here, and
    // the run being finalized keeps the outcome its own channels gave it — a notice
    // carries no run identity and can arrive late (16 s is the longest lag measured,
    // not a bound), so it can name a fault from an earlier run than this one.
    //
    // "Matched" is membership, not provenance: the stream is one this device's runs
    // were recorded on, which on a5 also carries binary load, AICPU init and callable
    // registration. So a refusal says a fault landed on a stream this runner uses, not
    // that a run caused it and not that a run was impaired. That is the availability
    // trade this policy takes deliberately — a late or recycled identity can refuse
    // work the device would have served.
    //
    // Result, health and resource retirement stay three decisions with three inputs:
    // a run can fail for its own reasons on a healthy card, and can succeed on a card
    // that faulted underneath it, both measured here.
    LOG_ERROR(
        "device %d: fault channel matched %llu notice(s) to its run streams (first code=%u, generation=%llu). "
        "Admission is refused until a confirmed reset retires this generation; no run's outcome is changed by it.",
        device_id_, static_cast<unsigned long long>(own), device_health_.first_error_code(),
        static_cast<unsigned long long>(device_health_.generation())
    );
    return own;
}

void DeviceRunnerBase::read_device_wall_ns(uint32_t pipeline_slot, const std::byte *phase_staging) {
    // Pull the per-thread AICPU phase records back from the device buffer that
    // AICPU writes through via KernelArgs::device_wall_data_base. (We can't use
    // the device_k_args_ shadow here — CANN's rtAicpuKernelLaunchExWithArgs
    // copies KernelArgs into AICPU-private memory at launch, so AICPU's writes
    // to its local copy don't propagate to device_k_args_.) Failure path is a
    // soft warn — the slot's record stays zeroed.
    if (pipeline_slot >= device_run_timing_.size()) return;
    DeviceRunTiming &out = device_run_timing_[pipeline_slot];
    out = DeviceRunTiming{};
    // The device this run was stamped on, and the unit its ticks are in, travel
    // with the result: the emit path must not read them off the runner, whose
    // state may already describe a later run.
    out.device_id = device_id_;
    out.sys_cnt_hz = device_sys_cnt_frequency_hz();
    if (!device_timing_armed_[pipeline_slot] ||
        !device_phase_capture_enabled(host_clock_alignment_log_required(pipeline_slot)))
        return;
    void *slot_ptr = submission_storage_[pipeline_slot]->device_wall;
    if (slot_ptr == nullptr) return;

    constexpr int kThreads = PLATFORM_MAX_AICPU_THREADS_JUST_FOR_LAUNCH;
    using BufferPrefix = DevicePhaseBufferPrefixStorage<kThreads>;
    static_assert(sizeof(BufferPrefix) == task_timing_tail_offset(kThreads), "device-phase prefix layout drift");
    if (phase_staging) std::atomic_thread_fence(std::memory_order_acquire);
    const auto read = [&](void *dst, size_t offset, size_t bytes) -> int {
        if (phase_staging) {
            std::memcpy(dst, phase_staging + offset, bytes);
            return 0;
        }
        return rtMemcpy(dst, bytes, static_cast<const std::byte *>(slot_ptr) + offset, bytes, RT_MEMCPY_DEVICE_TO_HOST);
    };
    BufferPrefix buf{};
    const int wall_rc = read(&buf, 0, sizeof(buf));
    if (wall_rc != 0) {
        LOG_WARN("rtMemcpy(device_phase) D2H failed: %d", wall_rc);
        return;
    }

    // A completed stream alone cannot identify the contents of reused GM
    // when an AICPU callback failed before reaching its entry gate.
    if (buf.header.phase_generation != submission_storage_[pipeline_slot]->phase_generation) return;

    // Callback and execution-role indices are independent. Reduce each slot separately.
    uint64_t start_cycles[NUM_AICPU_PHASES];
    uint64_t span_cycles[NUM_AICPU_PHASES];
    reduce_aicpu_phase_windows(buf.phases, kThreads, start_cycles, span_cycles);
    const auto &aicore_work = buf.header.aicore_work;
    if (aicore_work.start_cycle != 0 && aicore_work.end_cycle > aicore_work.start_cycle) {
        out.aicore_start_cycle = aicore_work.start_cycle;
        out.aicore_end_cycle = aicore_work.end_cycle;
        out.aicore_wall_ns =
            static_cast<uint64_t>(cycles_to_us(aicore_work.end_cycle - aicore_work.start_cycle) * 1000.0);
    }

    // Sub-phases and task slots share the callback start as their time origin.
    // With no complete RunWall, place them relative to the first complete phase.
    const uint64_t run_wall_start = start_cycles[static_cast<int>(AicpuPhase::RunWall)];
    constexpr int executor = static_cast<int>(AicpuPhase::Executor);
    uint64_t origin = run_wall_start;
    if (origin == kPhaseUnset) {
        origin = *std::min_element(start_cycles, start_cycles + NUM_AICPU_PHASES);
    }

    if (run_wall_start != kPhaseUnset) {
        // Retain the absolute ticks for gaps between consecutive runs.
        out.run_wall_start_cycles = run_wall_start;
        out.run_wall_end_cycles = run_wall_start + span_cycles[static_cast<int>(AicpuPhase::RunWall)];
    }
    // Convert shared boundaries from the same origin. Rounding each duration
    // separately can push a child a nanosecond past the end of its parent.
    for (int p = 0; p < NUM_AICPU_PHASES; ++p) {
        if (start_cycles[p] == kPhaseUnset || start_cycles[p] < origin) continue;
        const auto end = start_cycles[p] + span_cycles[p];
        if (p == executor && (run_wall_start == kPhaseUnset || end > out.run_wall_end_cycles)) continue;
        out.phase_start_ns[p] = static_cast<uint64_t>(cycles_to_us(start_cycles[p] - origin) * 1000.0);
        out.phase_ns[p] = static_cast<uint64_t>(cycles_to_us(end - origin) * 1000.0) - out.phase_start_ns[p];
    }
    out.wall_ns = out.phase_ns[static_cast<int>(AicpuPhase::RunWall)];

    // Only dispatched timing slots contribute to the phase timeline.
    constexpr int kTailRecords = task_timing_buffer_slots(kThreads);
    int tail_rc = read_task_timing_tail_if_used(buf.header, [&]() {
        TaskTimingRecord tail[kTailRecords] = {};
        const int rc = read(tail, task_timing_tail_offset(kThreads), sizeof(tail));
        if (rc != 0) return rc;
        resolve_task_timing_slots_ns(
            tail, kThreads, origin,
            [](uint64_t cyc) {
                return static_cast<uint64_t>(cycles_to_us(cyc) * 1000.0);
            },
            out.task_slot_dispatch_ns, out.task_slot_finish_ns
        );
        return 0;
    });
    if (tail_rc != 0) {
        LOG_WARN("rtMemcpy(task_timing) D2H failed: %d", tail_rc);
    }
}

int DeviceRunnerBase::init_runtime_args_with_metadata(
    Runtime &runtime, KernelArgsHelper &kernel_args, SlotPersistentArgs &slot
) {
    slot.scheduler_timeout_ms = timeout_config_.scheduler_timeout_ms;
    auto stopped = [](void *ctx) -> bool {
        return !static_cast<DeviceRunnerBase *>(ctx)->can_accept_run();
    };
    int rc = kernel_args.prepare_runtime_args(
        runtime, mem_alloc_, slot,
        [this](void **ptr, size_t bytes) {
            return allocate_required_pinned_host(ptr, bytes);
        },
        stopped, this
    );
    if (rc != 0) {
        if (requires_device_reset(rc)) note_device_unusable(rc);
        LOG_ERROR("prepare_runtime_args failed: %d", rc);
        return rc;
    }
    if (runtime_launch_entry_args_plan(runtime).supported) {
        const int32_t callable_id = runtime.get_active_callable_id();
        const auto registered = callables_.find(callable_id);
        if (registered == callables_.end()) return PTO_RUNTIME_ERR_INVALID_STATE;
        const auto identity = callable_entry_identity(
            callable_id, registered->second.residency_generation, registered->second.signature,
            execution_mode_latch_.is_kernel()
        );
        rc = kernel_args.prepare_entry_args(identity);
        if (rc != 0) return rc;
    }
    // Both runtimes publish on the bound AICPU stream inside the launch
    // transaction. The slot retains the pinned source until run retirement.
    // Log config and device ordinal are no longer published per-run on
    // KernelArgs — they were latched once into the AICPU SO globals by
    // simpler_aicpu_init (ensure_aicpu_initialized) at device init.
    return 0;
}

bool DeviceRunnerBase::can_join_diagnostic_run(const PreparedExecution &succ, const PreparedExecution &pred) const {
    const char *declined_by = nullptr;
    const bool joinable = classify_joined_diagnostic_run(succ, pred, &declined_by);
    // The scheduler can ask about the same successor on every retry.
    if (joinable && !succ.join_admitted_logged.exchange(true, std::memory_order_relaxed)) {
        LOG_INFO(
            "Joined diagnostic launch admitted for slot %u behind slot %u", succ.pipeline_slot, pred.pipeline_slot
        );
    } else if (!joinable && declined_by != nullptr &&
               !succ.join_declined_logged.exchange(true, std::memory_order_relaxed)) {
        LOG_WARN(
            "Joined diagnostic launch declined for slot %u behind slot %u: %s", succ.pipeline_slot, pred.pipeline_slot,
            declined_by
        );
    }
    return joinable;
}

bool DeviceRunnerBase::classify_joined_diagnostic_run(
    const PreparedExecution &succ, const PreparedExecution &pred, const char **declined_by
) const {
    // Configuration first, as one verdict: execution mode, agreeing settings
    // across all enabled device owners, and two distinct pipeline slots. Deciding
    // it there keeps the resource reads below off a pair its settings have
    // already disqualified -- each capacity read takes its collector's lock,
    // and this runs once per launch attempt.
    const simpler::dfx::JoinedDiagnosticVerdict verdict = simpler::dfx::classify_joined_diagnostic_pair(
        execution_mode_latch_.is_kernel(), simpler::dfx::JoinedDiagnosticRun::from(succ.dfx, succ.pipeline_slot),
        simpler::dfx::JoinedDiagnosticRun::from(pred.dfx, pred.pipeline_slot)
    );
    if (verdict != simpler::dfx::JoinedDiagnosticVerdict::kConfigurationAgrees) {
        *declined_by = simpler::dfx::joined_diagnostic_verdict_name(verdict);
        return false;
    }

    // A pair with no device diagnostic at all is not this path's business: the
    // ordinary early-enqueue route already carries it, and answering yes here
    // would claim a capability nothing was asked for.
    if (!succ.dfx.diagnostics_any()) {
        *declined_by = "the successor enables no device diagnostic";
        return false;
    }

    // The shape this successor would arm with. A mismatch means arming would
    // rebuild the collectors, which releases pools a predecessor is still
    // producing into — so it is a decline here rather than a rebuild there.
    if (succ.runtime == nullptr) {
        *declined_by = "the successor holds no runtime to read its shape from";
        return false;
    }
    if (collector_shape_is_stale(succ.num_aicore, succ.runtime->get_aicpu_thread_num(), succ.launch_aicpu_num)) {
        *declined_by = "the successor would arm the collectors with a different shape";
        return false;
    }

    return every_enabled_owner_can_admit(succ.dfx, succ.kernel_args.args.dfx_recording_key, declined_by);
}

bool DeviceRunnerBase::every_enabled_owner_can_admit(
    const DfxRunConfig &dfx, uint64_t recording_key, const char **declined_by
) const {
    // Read as one answer per owner, and the conjunction of all of them. Three
    // terms make up each: that the owner can tell two runs apart at all, that
    // it has a retained admission free, and that it has a terminal bank this
    // run could publish into.
    //
    // The first is not a capacity question. A collector with retention off
    // keeps one accumulator and resets it at the host's admission, so a
    // successor admitted against it would release records its predecessor has
    // not sealed — it is the absence of a bank, not a shortage of them, and no
    // amount of waiting fixes it. A run ordered behind the open ones with no
    // bank *left*, on the other hand, waits: this is a decline for this round
    // only, re-asked next round, and the banks come back as the runs ahead of
    // it report.
    if (dfx.core_swimlane_enabled() && !core_swimlane_can_admit_joined_run()) {
        *declined_by = "Core Swimlane capture has no available retained buffer";
        return false;
    }
    if (dfx.chip_swimlane_enabled()) {
        if (!chip_swimlane_collector_.can_admit_retained_run()) {
            *declined_by = "chip swimlane has no retained admission free";
            return false;
        }
        if (!chip_swimlane_collector_.has_free_run_terminal_bank()) {
            *declined_by = "chip swimlane has no terminal bank for this run";
            return false;
        }
    }
    if (dfx.dump_args_enabled()) {
        if (!dump_collector_.device_publishes_run_terminal()) {
            *declined_by = "ArgsDump publishes no per-run terminal, so it cannot tell two runs apart";
            return false;
        }
        if (!dump_collector_.can_admit_retained_run()) {
            *declined_by = "ArgsDump has no retained admission free";
            return false;
        }
        if (!dump_collector_.can_take_run_terminal_bank(recording_key)) {
            *declined_by = "ArgsDump has no terminal bank for this run";
            return false;
        }
    }
    if (dfx.pmu_enabled) {
        if (!pmu_collector_.device_publishes_run_terminal()) {
            *declined_by = "PMU publishes no per-run terminal, so it cannot tell two runs apart";
            return false;
        }
        if (!pmu_collector_.can_admit_retained_run()) {
            *declined_by = "PMU has no retained admission free";
            return false;
        }
        if (!pmu_collector_.can_take_run_terminal_bank(recording_key)) {
            *declined_by = "PMU has no terminal bank for this run";
            return false;
        }
    }
    // dep_gen's device side exists only where the graph is built on the device,
    // and the collector itself lives on the arch runner — so both the
    // host-orch question and the capacity one are answered through the hook.
    if (dfx.dep_gen_enabled && !dep_gen_can_admit_joined_run(recording_key)) {
        *declined_by = "DepGen cannot admit this run beside the one ahead of it";
        return false;
    }
    if (dfx.scope_stats_enabled) {
        if (!scope_stats_collector_.device_publishes_run_terminal()) {
            *declined_by = "ScopeStats publishes no per-run terminal, so it cannot tell two runs apart";
            return false;
        }
        if (!scope_stats_collector_.can_admit_retained_run()) {
            *declined_by = "ScopeStats has no retained admission free";
            return false;
        }
        if (!scope_stats_collector_.can_take_run_terminal_bank(recording_key)) {
            *declined_by = "ScopeStats has no terminal bank for this run";
            return false;
        }
    }
    return true;
}

void DeviceRunnerBase::resolve_run_terminal_banks(
    const DfxRunConfig &dfx, uint64_t recording_key, KernelArgsHelper &kernel_args
) const {
    // Written unconditionally, including the zeroes: the fields mean "this
    // run's bank", and argument storage is reused across runs, so a field left
    // alone would hand a successor its predecessor's address.
    kernel_args.args.args_dump_run_terminal_bank =
        dfx.dump_args_enabled() ? dump_collector_.run_terminal_bank_address(recording_key) : 0;
    kernel_args.args.pmu_run_terminal_bank =
        dfx.pmu_enabled ? pmu_collector_.run_terminal_bank_address(recording_key) : 0;
    kernel_args.args.dep_gen_run_terminal_bank = dfx.dep_gen_enabled ? dep_gen_run_terminal_bank(recording_key) : 0;
    kernel_args.args.scope_stats_run_terminal_bank =
        dfx.scope_stats_enabled ? scope_stats_collector_.run_terminal_bank_address(recording_key) : 0;
}

int DeviceRunnerBase::start_shared_collectors_for_run(
    const DfxRunConfig &dfx, const RunLocalDfxMetadata &run_metadata, DiagnosticAdmission *admission
) {
    // Read before the first owner is asked. A release that lands between this
    // read and a caller's wait has already advanced past it, so the caller
    // cannot park on a generation that is already stale — the whole of the
    // lost-wakeup argument.
    simpler::dfx::runs::AdmissionRefusal why = simpler::dfx::runs::AdmissionRefusal::None;
    if (admission != nullptr) {
        *admission = DiagnosticAdmission{};
        admission->credit_generation = credit_signal_.generation();
    }
    auto decline = [&](const char *owner) {
        if (admission != nullptr) {
            admission->refusal =
                why == simpler::dfx::runs::AdmissionRefusal::None ? simpler::dfx::runs::AdmissionRefusal::Fatal : why;
            admission->owner = owner;
        }
    };
    // All or nothing: an owner that declines after earlier ones admitted gives
    // their admissions back, and so does an exception unwinding through here.
    // Withdrawal is by run identity and is a no-op for an owner this run never
    // reached, so sweeping every enabled owner is exact rather than merely
    // convenient.
    bool admitted_all = false;
    struct RollbackGuard {
        DeviceRunnerBase *self;
        const DfxRunConfig &dfx;
        uint64_t recording_key;
        const bool *done;
        ~RollbackGuard() {
            if (!*done) self->undo_admission_attempt(dfx, recording_key);
        }
    } rollback{this, dfx, run_metadata.dfx_recording_key, &admitted_all};

    std::string recording;
    if (run_metadata.dfx_recording_key != 0) {
        recording = dfx.output.directory().string();
        if (recording.empty()) {
            LOG_ERROR("DFX: cannot reserve a recording under %s", dfx.output_prefix.c_str());
            decline("dfx_output");
            return PTO_RUNTIME_ERR_INTERNAL;
        }
    }

    // Open each enabled collector's window and start its mgmt + poll threads
    // now, just before kernels launch. Both halves belong here: begin_run()
    // drops the previous run's host records on the non-retained path, which
    // is only safe while this run holds the execution claim, and starting
    // earlier wastes CPU on empty queues and risks tripping ProfilerBase's
    // poll-loop idle-timeout if device-side init is slow.
    auto thread_factory = [this](std::function<void()> fn) {
        return create_thread(std::move(fn));
    };
    if (dfx.chip_swimlane_enabled()) {
        chip_swimlane_collector_.start(thread_factory);
        if (!chip_swimlane_collector_.run_begin_execution(
                run_metadata.dfx_recording_key, recording, dfx.chip_swimlane_level, run_metadata.core_types,
                run_metadata.core_type_count, run_metadata.host_orchestrated, run_metadata.artifact_identity, &why,
                run_metadata.host_invocation
            )) {
            decline("chip_swimlane");
            return PTO_RUNTIME_ERR_INTERNAL;
        }
    }
    const uint64_t recording_key = run_metadata.dfx_recording_key;
    if (dfx.dump_args_enabled()) {
        // Configuration picks the path, as it does for swimlane and PMU: a run
        // a retaining collector will not admit fails here, before any kernel is
        // submitted, rather than falling into the single-run reset that would
        // zero counters a predecessor's writer is still acknowledging against.
        if (dump_collector_.retains_runs()) {
            // Reader shards before admission: admitting a run waits for every
            // shard to acknowledge the new run table, and a shard that has not
            // been spawned cannot acknowledge anything.
            dump_collector_.start(thread_factory);
            if (!dump_collector_.run_begin(recording_key, recording, dfx.dump_args_level, &why)) {
                LOG_ERROR(
                    "ArgsDump: run %llu was not admitted for retained collection",
                    static_cast<unsigned long long>(recording_key)
                );
                decline("args_dump");
                return PTO_RUNTIME_ERR_INTERNAL;
            }
        } else {
            dump_collector_.begin_run(recording, dfx.dump_args_level, recording_key);
            dump_collector_.start(thread_factory);
        }
    }
    if (dfx.pmu_enabled) {
        // Before the window is programmed, not after: the reset this guards
        // against lands in the gaps between tasks, and the first of those gaps
        // opens as soon as the first core is armed.
        (void)pmu_lease_.acquire(device_id(), recording_key);
        // Configuration picks the path, exactly as it does for swimlane: a run
        // a retaining collector will not admit fails here, before any kernel is
        // submitted, rather than falling into the single-run reset that would
        // drop a predecessor's rows.
        if (pmu_collector_.retains_runs()) {
            // Reader shards before admission, and only here: admitting a run
            // waits for every shard to acknowledge the new recording table, and a
            // shard that has not been spawned cannot acknowledge anything.
            pmu_collector_.start(thread_factory);
            if (!pmu_collector_.run_begin(recording_key, make_pmu_csv_path(recording), dfx.pmu_event_type, &why)) {
                LOG_ERROR(
                    "PmuCollector: run %llu was not admitted for retained collection",
                    static_cast<unsigned long long>(recording_key)
                );
                decline("pmu");
                return PTO_RUNTIME_ERR_INTERNAL;
            }
        } else {
            // The default path keeps its order: the window is opened, then the
            // threads that serve it start.
            if (!pmu_collector_.begin_run(make_pmu_csv_path(recording), dfx.pmu_event_type, recording_key)) {
                decline("pmu");
                return PTO_RUNTIME_ERR_INTERNAL;
            }
            pmu_collector_.start(thread_factory);
        }
    }
    if (dfx.scope_stats_enabled) {
        // Configuration picks the path, as it does for the other retaining
        // collectors: a run a retaining ScopeStats will not admit fails here,
        // before any kernel is submitted. The refusal that matters is the
        // quarantine one — `begin_run` would clear the very records a run
        // whose completion could not be proved is still holding.
        if (scope_stats_collector_.retains_runs()) {
            scope_stats_collector_.start(thread_factory);
            if (!scope_stats_collector_.run_begin(recording_key, recording, &why, run_metadata.scope_stats_capacity)) {
                LOG_ERROR(
                    "ScopeStats: run %llu was not admitted for retained collection",
                    static_cast<unsigned long long>(recording_key)
                );
                decline("scope_stats");
                return PTO_RUNTIME_ERR_INTERNAL;
            }
        } else {
            // Recorded windows can keep the collector threads resident.
            // Producer state is initialized at this run's device entry.
            scope_stats_collector_.begin_run(recording_key, run_metadata.scope_stats_capacity);
            scope_stats_collector_.start(thread_factory);
        }
    }
    // Every enabled owner admitted. From here the run owns their slots and the
    // guard must not take them back; the boundary that retires them is this
    // run's own close, or `withdraw_unlaunched_collectors_for_run` if the
    // launch turns out to have submitted nothing.
    admitted_all = true;
    return 0;
}

void DeviceRunnerBase::undo_admission_attempt(const DfxRunConfig &dfx, uint64_t recording_key) noexcept {
    bool restored = false;
    {
        // Giving an owner's slot back restores the state every waiter already
        // saw before this attempt, so it is progress for nobody — and notifying
        // there would wake this very thread onto its own bump, letting a
        // repeated attempt manufacture its own wake every round while the
        // blocking owner frees nothing. Thread-local, because the thread
        // undoing an attempt is the thread that made it; a release on any other
        // thread still advances past this attempt's snapshot.
        simpler::dfx::credit::DiagnosticCreditSignal::SuppressSelfNotify quiet;
        restored = withdraw_unlaunched_collectors_for_run(dfx, recording_key);
    }
    // An owner that could not give its slot back restored nothing: it
    // quarantined this run or is fatal, and the capacity every waiter last
    // observed is gone for good. That is a real event — the opposite of the
    // absence of one — so it is published here, outside the suppression, and a
    // waiter learns it by re-attempting rather than by spending its whole
    // deadline on a wake nobody will raise.
    if (!restored) credit_signal_.advance();
}

bool DeviceRunnerBase::withdraw_unlaunched_collectors_for_run(
    const DfxRunConfig &dfx, uint64_t recording_key
) noexcept {
    // Only for a launch that submitted nothing. `start_shared_collectors_for_run`
    // admits a run into a retained slot before any submission, so a transaction
    // that ends at `NotStarted` would otherwise leave that slot occupied and
    // targetless — invisible to the writer and to a flush, and two of them
    // exhaust the capacity the next admission waits on.
    //
    // The result is each owner's answer to "is this slot back", conjoined: an
    // owner that never admitted this run answers yes, and one that quarantined
    // it or is fatal answers no. The caller needs the distinction because only
    // the first is a restoration of what every waiter already saw.
    dfx_execution_.cancel(recording_key);
    bool restored = !dfx.core_swimlane_enabled() || withdraw_core_swimlane_run(recording_key);
    if (dfx.pmu_enabled && pmu_collector_.retains_runs() && !pmu_collector_.recorded_window_open(recording_key)) {
        // Nothing may escape a rollback path, for the reason given below. A
        // throw is not a proof of release, so it settles the way a refusal does.
        try {
            restored = pmu_collector_.abandon_run(recording_key) && restored;
        } catch (...) {
            restored = false;
        }
    }
    if (dfx.pmu_enabled && !pmu_collector_.recorded_window_open(recording_key)) {
        // Unconditional on purpose: the lease drops a reference only for an
        // recording that holds one, so a run refused before the acquire ran and a
        // run whose acquire failed both give back nothing here.
        try {
            pmu_lease_.release(recording_key);
        } catch (...) {}
    }
    if (dfx.dump_args_enabled() && dump_collector_.retains_runs() &&
        !dump_collector_.recorded_window_open(recording_key)) {
        try {
            restored = dump_collector_.abandon_run(recording_key) && restored;
        } catch (...) {
            restored = false;
        }
    }
    if (dfx.scope_stats_enabled && scope_stats_collector_.retains_runs()) {
        // Void by contract: this owner holds its own receipts and frees the
        // slot under its own lock, so it has no acknowledgement to fail and no
        // quarantine to report from here.
        try {
            scope_stats_collector_.abandon_run(recording_key);
        } catch (...) {
            restored = false;
        }
    }
    // DepGen's admission lives on the arch runner, so it is given back through
    // the hook. This sits with the other per-collector withdrawals and ahead of
    // the swimlane gates below: those return early, and a run with dep_gen on
    // and swimlane off would otherwise keep an export slot no writer and no
    // flush can see — two of them exhaust admission for the runner's life.
    if (dfx.dep_gen_enabled && dep_gen_retains_runs()) {
        withdraw_dep_gen_run(recording_key);
    }
    if (!dfx.chip_swimlane_enabled() || recording_key == 0 ||
        chip_swimlane_collector_.recorded_window_open(recording_key))
        return restored;
    try {
        const bool abandoned = chip_swimlane_collector_.abandon_run(recording_key);
        if (abandoned) chip_swimlane_collector_.release_run_terminal_bank(recording_key);
        restored = abandoned && restored;
    } catch (...) {
        restored = false;
    }
    return restored;
}

int DeviceRunnerBase::flush_diagnostics(int timeout_ms, std::string *error) {
    // The execution service and all collectors share one deadline. Report
    // every failure even if a preceding wait consumed the whole budget.
    //
    // Deliberately not gated on `retains_runs()`: PMU keeps a sticky error
    // record for the runner's whole life, so a failure recorded before a
    // collector rebuild turned retention off must still be reported here.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    auto remaining_ms = [&deadline]() -> int {
        const auto left =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now()).count();
        if (left <= 0) return 0;
        return static_cast<int>(left);
    };
    std::string swimlane_error;
    std::string pmu_error;
    std::string dump_error;
    std::string scope_stats_error;
    std::string dep_gen_error;
    std::string host_graph_error;
    std::string core_swimlane_error;
    const bool drained = dfx_execution_.flush(remaining_ms());
    const char *transport_error = dfx_execution_.error();
    const std::string execution_error =
        transport_error != nullptr ? transport_error : (drained ? "" : "timed out waiting for DFX publications");
    bool ok = execution_error.empty();
    // Gated on whether this collector has ever retained, not on whether it
    // retains now: the same reason PMU's arm below is ungated. A failure
    // recorded under retention has to survive the rebuild or reconfiguration
    // that turned retention off, and a collector that never retained has
    // nothing here that its own runs did not already report.
    if (chip_swimlane_collector_.ever_retained() &&
        !chip_swimlane_collector_.flush_retained_runs(remaining_ms(), &swimlane_error)) {
        ok = false;
    }
    if (!dump_collector_.flush_retained_runs(remaining_ms(), &dump_error)) {
        ok = false;
    }
    if (!pmu_collector_.flush_retained_runs(remaining_ms(), &pmu_error)) {
        ok = false;
    }
    // Deliberately not gated on `retains_runs()`, for the same reason PMU's arm
    // is not: a sticky failure recorded before a collector rebuild reconfigured
    // retention off must still be reported here. With retention never
    // configured the call has nothing to wait for and nothing to report.
    if (!scope_stats_collector_.flush_retained_runs(remaining_ms(), &scope_stats_error)) {
        ok = false;
    }
    // DepGen lives on the arch runner, so it is reached through the hook. The
    // arm is deliberately ungated, for the same reason PMU's is: a failure
    // recorded before a collector rebuild reconfigured retention off must
    // still be reported here, and a collector that retains nothing has
    // nothing to wait for and nothing to report.
    if (!dep_gen_flush_retained(remaining_ms(), &dep_gen_error)) {
        ok = false;
    }
    // The host-built graph's own owner. Ungated for the same reason as the arms
    // above: a failure recorded before retention was reconfigured off must still
    // be reported, and an exporter holding nothing has nothing to wait for.
    if (!host_graph_exporter_.flush_retained_runs(remaining_ms(), &host_graph_error)) {
        ok = false;
    }
    if (!flush_core_swimlane_runs(remaining_ms(), &core_swimlane_error)) ok = false;
    if (ok) return 0;
    if (error != nullptr) {
        *error = swimlane_error;
        for (const std::string &part :
             {execution_error, dump_error, pmu_error, scope_stats_error, dep_gen_error, host_graph_error,
              core_swimlane_error}) {
            if (part.empty()) continue;
            if (!error->empty()) *error += "; ";
            *error += part;
        }
    }
    return PTO_RUNTIME_ERR_INTERNAL;
}

void DeviceRunnerBase::finish_retained_runs() {
    chip_swimlane_collector_.finish_retained_runs();
    dump_collector_.finish_retained_runs();
    pmu_collector_.finish_retained_runs();
    scope_stats_collector_.finish_retained_runs();
    dep_gen_finish_retained();
    host_graph_exporter_.finish_retained_runs();
}

bool DeviceRunnerBase::seal_host_dep_gen_graph(const DfxRunConfig &dfx) noexcept {
    if (!dfx.dep_gen_enabled || !host_graph_exporter_.retains_runs()) return true;
    // The hand-off is passed in rather than called: this base names no runtime
    // symbol, and the weak `take` a device-capturing runtime links reports that
    // there is nothing here to publish.
    return host_graph_exporter_.seal(dfx.output_prefix, &dep_gen_host_graph_take);
}

void DeviceRunnerBase::write_host_phase_records_artifact(const std::string &output_prefix, uint32_t pipeline_slot) {
    if (pipeline_slot >= host_phase_runs_.size()) return;
    simpler::dfx::HostPhaseRecordStore &records = host_phase_runs_[pipeline_slot].records;
    // Per-event view of the prepare path. Every phase it records is produced on
    // the host during bind, and the store is finished before launch, so this
    // touches no device state and is callable from any point after bind --
    // including a path that never launches. Keyed on the run's output_prefix
    // because it is non-empty exactly when this run produces diagnostic
    // artifacts, and on the store having finished a pass, which is what a
    // host-orchestrating runtime leaves behind. The store writes a pass at most
    // once, so every path that can end a run calls this unconditionally.
    if (!output_prefix.empty() && records.finished()) {
        try {
            (void)records.write_records_jsonl(make_host_phase_records_path(output_prefix));
        } catch (...) {
            // Optional diagnostics must not interrupt slot release or the other collectors.
            LOG_WARN("Could not export host phase records for slot %u", pipeline_slot);
        }
    }
}

int DeviceRunnerBase::close_args_dump_run_boundary(
    const DfxRunConfig &dfx, uint64_t recording_key, bool device_execution_complete, bool device_producers_stopped
) {
    if (dump_collector_.recorded_window_open(recording_key)) return 0;
    if (!dump_collector_.retains_runs()) {
        return dump_collector_.close_ordinary_run(device_execution_complete || device_producers_stopped);
    }
    // A retained run keeps only the run boundary's device-side reads — this
    // run's terminal lane state and, for a lane whose handover its receipt
    // ledger can decide, an unpublished buffer's records and payload — and
    // hands the rest to the writer. No quiesce: the pipeline is shared with the
    // successor, and draining it here is what the per-queue cut replaces.
    //
    // `device_execution_complete` is what the caller observed of this run's
    // fence, and it is the whole of this collector's "this run finished" proof:
    // the recovery path clears it, and a producer may then never have reached
    // its own flush — or may still be running on a card a bounded drain did not
    // prove clean.
    (void)dfx;
    // Non-zero when the close could not prove this run's published buffers were
    // processed into host-owned storage inside its execution claim. That is an
    // ownership failure, not a file annotation, so it travels out of here.
    const int rc = dump_collector_.run_close(recording_key, device_execution_complete);
    simpler::dfx::runs::settle_failed_run_terminal_bank(
        dump_collector_, recording_key, device_execution_complete, device_producers_stopped
    );
    return rc;
}

void DeviceRunnerBase::close_pmu_run_boundary(
    const DfxRunConfig &dfx, uint64_t recording_key, bool device_execution_complete, bool device_producers_stopped
) {
    if (pmu_collector_.recorded_window_open(recording_key)) return;
    // The lease covers the device-side counting window, which this boundary
    // ends; the host-side writing that follows touches no PMU register. A
    // successor already past its own open holds its own reference, so the
    // channel survives this release for as long as any run still counts.
    struct LeaseRelease {
        AicorePmuLease *lease;
        uint64_t key;
        ~LeaseRelease() { lease->release(key); }
    } lease_release{&pmu_lease_, recording_key};

    if (!pmu_collector_.retains_runs()) {
        pmu_collector_.quiesce();
        pmu_collector_.reconcile_counters();
        return;
    }
    // A retained run keeps only the run boundary's device-side reads — the
    // per-core counters and the buffers the cores still hold — and hands the
    // rest to the writer. No quiesce: the pipeline is shared with the
    // successor, and draining it here is what the per-queue cut replaces.
    //
    // `device_execution_complete` is what the caller observed of this run's
    // fence, and it is the whole of PMU's "this run finished" proof: the
    // recovery path clears it, and a producer may then never have reached its
    // own close.
    (void)dfx;
    pmu_collector_.run_close(recording_key, device_execution_complete);
    simpler::dfx::runs::settle_failed_run_terminal_bank(
        pmu_collector_, recording_key, device_execution_complete, device_producers_stopped
    );
}

void DeviceRunnerBase::close_scope_stats_run_boundary(
    const DfxRunConfig &dfx, uint64_t recording_key, bool device_execution_complete, bool device_producers_stopped
) {
    if (!scope_stats_collector_.retains_runs()) {
        scope_stats_collector_.close_ordinary_run(
            dfx.output.directory().string(), device_execution_complete || device_producers_stopped
        );
        return;
    }
    // A retained run keeps the boundary's ownership steps — the receive drain
    // and the terminal read — and hands only the rendering and the file write
    // to the writer. `device_execution_complete` is what the caller observed of
    // this run's fence and is the whole of this collector's completion proof:
    // without it nothing shared is read and the run produces no artifact.
    (void)dfx;
    scope_stats_collector_.run_close(recording_key, device_execution_complete);
    simpler::dfx::runs::settle_failed_run_terminal_bank(
        scope_stats_collector_, recording_key, device_execution_complete, device_producers_stopped
    );
}

int DeviceRunnerBase::teardown_shared_collectors_after_run(
    const DfxRunConfig &dfx, uint32_t pipeline_slot, uint64_t recording_key, bool device_execution_complete
) {
    // Tear down collectors. stop() joins mgmt then collector in the only safe
    // order (mgmt's final-drain pass into L2 has poll as its consumer).
    // Diagnostic exports use the per-task output prefix the user set on
    // CallConfig (CallConfig::validate() enforces non-empty upstream).
    //
    // Collector publication and ownership failures follow any device error in
    // the caller's result. Retained ordinary publication remains asynchronous.
    if (dfx.chip_swimlane_enabled() && chip_swimlane_collector_.recorded_window_open(recording_key)) return 0;
    int diagnostic_rc = 0;
    if (dfx.chip_swimlane_enabled() && recording_key != 0) {
        simpler::dfx::runs::close_run_boundary(
            chip_swimlane_collector_, recording_key, device_execution_complete, /*device_producers_stopped=*/false,
            [this, pipeline_slot, recording_key] {
                publish_host_phase_records_to_swimlane(pipeline_slot, recording_key);
            }
        );
        if (!chip_swimlane_collector_.retains_runs()) {
            std::string error;
            if (!chip_swimlane_collector_.flush_retained_runs(
                    simpler::dfx::runs::kCutAckBudgetMs * 8, &error, recording_key
                )) {
                LOG_ERROR("ChipSwimlane ordinary publication failed: %s", error.c_str());
                diagnostic_rc = PTO_RUNTIME_ERR_INTERNAL;
            }
        }
    }

    write_host_phase_records_artifact(dfx.output_prefix, pipeline_slot);

    if (dfx.dump_args_enabled()) {
        const int rc = close_args_dump_run_boundary(dfx, recording_key, device_execution_complete, false);
        if (diagnostic_rc == 0) diagnostic_rc = rc;
    }

    if (dfx.pmu_enabled) {
        close_pmu_run_boundary(dfx, recording_key, device_execution_complete, /*device_producers_stopped=*/false);
    }

    if (dfx.scope_stats_enabled) {
        close_scope_stats_run_boundary(
            dfx, recording_key, device_execution_complete, /*device_producers_stopped=*/false
        );
    }
    return diagnostic_rc;
}

bool DeviceRunnerBase::try_acquire_native_run(
    const void *owner, const NativeRunIdentity &identity, LaunchPermit *permit, const NativeRunJoin *join
) {
    if (owner == nullptr || permit == nullptr) return false;
    std::lock_guard<std::mutex> lk(native_run_mu_);
    bool reserved = false;
    for (const NativeRunReservation &reservation : native_run_reservations_) {
        if (reservation.owner == owner) {
            reserved = true;
            break;
        }
    }
    if (!reserved) return false;
    if (native_run_claim_index(owner) < active_native_run_count_) return false;
    if (active_native_run_count_ >= active_native_runs_.size()) return false;
    if (active_native_run_count_ != 0) {
        // Only a run that presents the predecessor it was ordered behind may
        // join an occupied claim, and that predecessor must be the newest
        // holder: a join naming an older one would leave a run between the two
        // unordered with respect to this one.
        if (join == nullptr || join->predecessor_owner == nullptr) return false;
        const NativeRunClaim &newest = active_native_runs_[active_native_run_count_ - 1];
        if (newest.owner != join->predecessor_owner) return false;
        if (newest.identity != join->predecessor_identity) return false;
    }
    active_native_runs_[active_native_run_count_] = NativeRunClaim{owner, identity};
    ++active_native_run_count_;
    *permit = LaunchPermit(identity);
    return true;
}

void DeviceRunnerBase::release_native_run(const void *owner) {
    std::lock_guard<std::mutex> lk(native_run_mu_);
    const size_t index = native_run_claim_index(owner);
    if (index >= active_native_run_count_) return;
    for (size_t next = index + 1; next < active_native_run_count_; ++next) {
        active_native_runs_[next - 1] = active_native_runs_[next];
    }
    --active_native_run_count_;
    active_native_runs_[active_native_run_count_] = NativeRunClaim{};
}

size_t DeviceRunnerBase::native_run_claim_index(const void *owner) const {
    if (owner == nullptr) return active_native_runs_.size();
    for (size_t i = 0; i < active_native_run_count_; ++i) {
        if (active_native_runs_[i].owner == owner) return i;
    }
    return active_native_runs_.size();
}

bool DeviceRunnerBase::native_run_active() const {
    std::lock_guard<std::mutex> lk(native_run_mu_);
    return active_native_run_count_ != 0;
}

void DeviceRunnerBase::invalidate_graph_staging(uint32_t pipeline_slot) {
    if (pipeline_slot >= graph_staging_.size()) return;
    // The bytes stay: the block is grow-only storage the slot's next occupant
    // reuses, and a bind writes every object it ships. What is withdrawn is the
    // claim that they describe a run ready to continue.
    graph_staging_[pipeline_slot].bytes.clear();
}

bool DeviceRunnerBase::native_run_owned_by(const void *owner) const {
    std::lock_guard<std::mutex> lk(native_run_mu_);
    return native_run_claim_index(owner) < active_native_run_count_;
}

size_t DeviceRunnerBase::native_run_claim_count() const {
    std::lock_guard<std::mutex> lk(native_run_mu_);
    return active_native_run_count_;
}

bool DeviceRunnerBase::try_reserve_native_run(
    const void *owner, uint32_t pipeline_slot, uint32_t arena_bank, bool allow_prepared_successor,
    bool independent_preparation, const NativeRunIdentity &identity
) {
    if (owner == nullptr || pipeline_slot >= granted_run_resource_sets_ || arena_bank >= granted_run_resource_sets_) {
        return false;
    }
    std::lock_guard<std::mutex> lk(native_run_mu_);

    for (const NativeRunReservation &reservation : native_run_reservations_) {
        if (reservation.owner == nullptr) continue;
        if (reservation.owner == owner || reservation.pipeline_slot == pipeline_slot) {
            return false;
        }
        const bool holds_claim = native_run_claim_index(reservation.owner) < active_native_run_count_;
        if (independent_preparation || reservation.independent_preparation) {
            // A completed node has retained its backing before another bind may
            // detach it. An unfinished prepare still owns shared arena/config
            // mutation until publication succeeds or cleanup removes its reservation.
            if (!independent_preparation || !reservation.independent_preparation || holds_claim ||
                reservation.preparation_state != NativeRunPreparationState::Prepared)
                return false;
        } else if (!allow_prepared_successor || !reservation.permits_prepared_successor || !holds_claim) {
            return false;
        }
    }

    for (NativeRunReservation &reservation : native_run_reservations_) {
        if (reservation.owner == nullptr) {
            native_run_observations_.emplace(owner, independent_preparation);
            reservation = NativeRunReservation{
                owner, pipeline_slot, arena_bank, allow_prepared_successor, independent_preparation
            };
            reservation.identity = identity;
            reservation.identity.pipeline_slot = pipeline_slot;
            return true;
        }
    }
    return false;
}

void DeviceRunnerBase::mark_native_run_prepared(const void *owner, const PreparedRunUse &use) {
    if (owner == nullptr) return;
    std::lock_guard<std::mutex> lk(native_run_mu_);
    for (NativeRunReservation &reservation : native_run_reservations_) {
        if (reservation.owner == owner) {
            reservation.prepared_heap_base = use.resources()->heap_base();
            reservation.preparation_state = NativeRunPreparationState::Prepared;
            return;
        }
    }
}

bool DeviceRunnerBase::arena_bank_shared_with_other_run(const void *owner, uint32_t arena_bank) const {
    if (arena_bank >= granted_run_resource_sets_) return false;
    std::lock_guard<std::mutex> lk(native_run_mu_);
    for (const NativeRunReservation &reservation : native_run_reservations_) {
        if (reservation.owner == nullptr || reservation.owner == owner) continue;
        if (reservation.arena_bank == arena_bank) return true;
    }
    return false;
}

size_t DeviceRunnerBase::snapshot_native_run_reservations(NativeRunReservationRow *rows, size_t capacity) const {
    if (rows == nullptr || capacity == 0) return 0;
    size_t written = 0;
    std::lock_guard<std::mutex> lk(native_run_mu_);
    for (const NativeRunReservation &reservation : native_run_reservations_) {
        if (reservation.owner == nullptr) continue;
        if (written == capacity) break;
        rows[written] = NativeRunReservationRow{
            reservation.owner, reservation.pipeline_slot, reservation.arena_bank, reservation.prepared_heap_base
        };
        ++written;
    }
    return written;
}

void DeviceRunnerBase::release_native_run_reservation(const void *owner) {
    if (owner == nullptr) return;
    std::lock_guard<std::mutex> lk(native_run_mu_);
    for (NativeRunReservation &reservation : native_run_reservations_) {
        if (reservation.owner == owner) {
            reservation = NativeRunReservation{};
            return;
        }
    }
}

void DeviceRunnerBase::release_native_run_observation(const void *owner) {
    std::lock_guard<std::mutex> lk(native_run_mu_);
    native_run_observations_.erase(owner);
}

bool DeviceRunnerBase::owns_native_run_observation(const void *owner) const {
    std::lock_guard<std::mutex> lock(native_run_mu_);
    return native_run_observations_.count(owner) != 0;
}

bool DeviceRunnerBase::has_retirable_predecessor(uint32_t preparing_slot) const {
    std::lock_guard<std::mutex> lock(native_run_mu_);
    for (const auto &reservation : native_run_reservations_) {
        if (!reservation.owner || reservation.pipeline_slot != preparing_slot || reservation.independent_preparation)
            continue;
        // An ended eager run retains its observation until result collection. Capture and
        // caller-owned leases have no retirement that the eager lane can drive.
        return std::any_of(native_run_observations_.begin(), native_run_observations_.end(), [&](const auto &row) {
            const auto &[owner, caller_owned] = row;
            return !caller_owned && owner != reservation.owner;
        });
    }
    return false;
}

bool DeviceRunnerBase::has_ordered_calendar_reservation(uint32_t pipeline_slot) const {
    if (execution_mode_latch_.latched_mode() != SIMPLER_MODE_PROGRAM) return false;
    std::lock_guard<std::mutex> lock(native_run_mu_);
    return std::any_of(native_run_reservations_.begin(), native_run_reservations_.end(), [&](const auto &reservation) {
        return reservation.owner != nullptr && reservation.pipeline_slot == pipeline_slot &&
               !reservation.independent_preparation;
    });
}

bool DeviceRunnerBase::native_runs_outstanding(bool include_caller_owners) const {
    std::lock_guard<std::mutex> lk(native_run_mu_);
    for (const auto &[owner, caller_owned] : native_run_observations_) {
        if (include_caller_owners || !caller_owned) return true;
    }
    for (const NativeRunReservation &reservation : native_run_reservations_) {
        if (reservation.owner == nullptr) continue;
        // An independently prepared run already holds its own callable lease.
        // A prepare still in progress must finish acquiring that lease first.
        if (!include_caller_owners && reservation.independent_preparation &&
            reservation.preparation_state == NativeRunPreparationState::Prepared)
            continue;
        return true;
    }
    return false;
}

bool DeviceRunnerBase::fresh_callable_addition_allowed() const {
    std::lock_guard<std::mutex> lock(native_run_mu_);
    for (const auto &[owner, caller_owned] : native_run_observations_) {
        if (!caller_owned) return false;
    }
    for (const auto &reservation : native_run_reservations_) {
        if (reservation.owner != nullptr) return false;
    }
    return true;
}

void DeviceRunnerBase::install_credit_release_notifiers() {
    // Exactly once per runner, and before any collector thread exists: the
    // first call runs during the first run's arming, which precedes every
    // `collector.start(thread_factory)`. A second assignment would write a
    // `std::function` a background writer may be calling at that moment —
    // releases run outside the collector locks — and assigning the same
    // lambda is no defence, because the race is on the object and not on its
    // value. Installed once, the callbacks are immutable for the runner's
    // life, which is what makes them safe to call from any writer.
    if (credit_notifiers_installed_) return;
    credit_notifiers_installed_ = true;
    // Every collector, not only the ones this run enabled: a collector whose
    // owner is off raises nothing anyway, and one enabled by a later run must
    // already be wired when its first writer publishes.
    auto notify = [this] {
        credit_signal_.advance();
    };
    chip_swimlane_collector_.set_credit_release_notifier(notify);
    dump_collector_.set_credit_release_notifier(notify);
    pmu_collector_.set_credit_release_notifier(notify);
    scope_stats_collector_.set_credit_release_notifier(notify);
    install_dep_gen_credit_release_notifier(notify);
}

int DeviceRunnerBase::open_run_terminal_banks_for_enabled_owners(const DfxRunConfig &dfx) {
    install_credit_release_notifiers();
    // Terminal storage must be initialized before admission. An enabled
    // retained owner cannot silently fall back to shared live counters.
    auto report = [](const char *owner, bool opened) -> int {
        if (opened) return 0;
        LOG_ERROR("%s: per-run terminal backing could not be initialized", owner);
        return PTO_RUNTIME_ERR_INTERNAL;
    };
    if (dfx.dump_args_enabled() && dump_collector_.retains_runs() && !dump_collector_.device_publishes_run_terminal()) {
        if (int rc =
                report("ArgsDump", dump_collector_.open_run_terminal_banks(dump_collector_.terminal_producer_count()));
            rc != 0)
            return rc;
    }
    if (dfx.pmu_enabled && pmu_collector_.retains_runs() && !pmu_collector_.device_publishes_run_terminal()) {
        if (int rc = report(
                "PmuCollector", pmu_collector_.open_run_terminal_banks(pmu_collector_.terminal_producer_count())
            );
            rc != 0)
            return rc;
    }
    if (dfx.scope_stats_enabled && scope_stats_collector_.retains_runs() &&
        !scope_stats_collector_.device_publishes_run_terminal()) {
        if (int rc =
                report("ScopeStats", scope_stats_collector_.open_run_terminal_banks(SCOPE_STATS_TERMINAL_PRODUCERS));
            rc != 0)
            return rc;
    }
    return open_dep_gen_run_terminal_banks(dfx);
}

bool DeviceRunnerBase::retained_consumers_outstanding() const {
    // An unpublished slot on any owner means a writer may still read that
    // owner's pools. Asked of every collector rather than only the ones this
    // run enabled: a rebuild frees what a *previous* run's owner allocated,
    // and this run's configuration says nothing about that.
    if (!chip_swimlane_collector_.retained_runs_idle()) return true;
    if (!dump_collector_.retained_runs_idle()) return true;
    if (!pmu_collector_.retained_runs_idle()) return true;
    if (!scope_stats_collector_.retained_runs_idle()) return true;
    return dep_gen_retained_runs_outstanding();
}
