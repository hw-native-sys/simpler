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
 * Device Runner - Ascend Device Execution Utilities
 *
 * This module provides utilities for launching and managing AICPU and AICore
 * kernels on Ascend devices using CANN runtime APIs.
 *
 * Key Components:
 * - KernelArgsHelper: Helper for managing kernel arguments with device memory
 * - DeviceRunner: kernel launching and execution
 */

#pragma once

#include <acl/acl.h>
#include <runtime/rt.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>

#include "host/run_stream_pair_pool.h"
#include "host/scheduler_notification_cache.h"

#include "callable.h"
#include "prepare_callable_common.h"
#include "runtime_c_api.h"
#include "utils/device_arena.h"
#include "calendar_fault_recovery.h"
#include "device_runner_base.h"     // common DeviceRunnerBase
#include "device_runner_helpers.h"  // common KernelArgsHelper
#include "common/kernel_args.h"
#include "common/memory_barrier.h"
#include "common/chip_swimlane_profiling.h"
#include "common/platform_config.h"
#include "common/unified_log.h"
#include "host/function_cache.h"
#include "host/memory_allocator.h"
#include "host/chip_swimlane_collector.h"
#include "host/pmu_collector.h"
#include "host/dep_gen_collector.h"
#include "host/scope_stats_collector.h"
#include "host/args_dump_collector.h"
#include "aicpu_loader/host/load_aicpu_op.h"
#include "runtime.h"
#include "aicpu_topology_probe.h"
#include "aicpu_launch_state_cache.h"
#include "host/core_swimlane_retained_runs.h"

// KernelArgsHelper is defined in
// src/common/platform/onboard/host/device_runner_helpers.h (included above).

/**
 * Device runner for kernel execution
 *
 * This class provides a unified interface for launching AICPU and AICore
 * kernels on Ascend devices. It handles:
 * - Device initialization and resource management
 * - ChipTensor memory allocation and data transfer
 * - AICPU kernel launching with dynamic arguments
 * - AICore kernel registration and launching
 * - Coordinated execution of both kernel types
 * - Runtime execution workflow
 */
class DeviceRunner : public DeviceRunnerBase {
    friend class RunRetentionProbePeer;

public:
    bool supports_caller_pmu() const override { return SIMPLER_DFX != 0; }
    bool supports_caller_swimlane() const override { return SIMPLER_DFX != 0; }
    bool supports_caller_args_dump() const override { return SIMPLER_DFX != 0; }

    DeviceRunner() = default;
    int acquire_scheduler_notifications(
        uint32_t slot, SchedulerNotificationPurpose purpose, size_t count, SchedulerDoneNotifications *out
    ) override;
    ~DeviceRunner();
    std::thread create_thread(std::function<void()> fn) override;

    // `setup_static_arena`, `allocate_tensor`, `free_tensor`,
    // `copy_to_device`, `copy_from_device`,
    // `acquire_pooled_{gm_heap,gm_sm,runtime_arena}`,
    // `attach_current_thread`, `ensure_device_initialized`,
    // `print_handshake_results`, `set_executors`, `set_dispatcher_binary`,
    // `device_id`, `last_device_wall_ns`, `launch_aicpu_payload`, and
    // `launch_aicore_kernel` are inherited from `DeviceRunnerBase`.

    // The blocking entry point composes these operations. enqueue owns rollback
    // until the AICPU launch marker; drain takes that ownership on success.
    int prepare_execution(
        Runtime &runtime, const CallConfig &config, uint32_t pipeline_slot, const NativeRunIdentity &identity,
        std::unique_ptr<PreparedExecution> *prepared
    ) override;
    void abandon_prepared_execution(PreparedExecution &prepared) noexcept override;
    int poll_execution(const ActiveExecution &active) override;
    int wait_execution_proofs(ActiveExecution &active) override;
    std::optional<int> progress_execution_proofs(ActiveExecution &active) override;
    int retire_completed_execution(ActiveExecution &active) override;
    DrainOutcome drain_execution(ActiveExecution &active) override;
    bool can_accept_run() const override {
        return !device_unusable_.load(std::memory_order_acquire) && !core_swimlane_runs_.poisoned();
    }

    bool can_accept_caller_memory() const override {
        // A close retry after the storage sweep may only finish releasing ACL references.
        return !device_sweep_clean_.has_value() && can_accept_run();
    }

    /**
     * Whether a run may be ordered behind another on this runner right now.
     *
     * A joined launch waits on the predecessor's boundary event on its own
     * AICPU stream, which may be a different caller stream. A poisoned runner
     * quarantines its boundary events and cannot accept a new dependency.
     */
    bool ready_to_join_launch() const override { return can_accept_run(); }
    void mark_run_streams_stale() override { run_streams_.mark_stale(); }
    size_t run_stream_set_create_count() const override { return run_streams_.created_count(); }

    // `set_chip_swimlane_enabled`, `set_dump_args_enabled`,
    // `set_pmu_enabled`, `set_scope_stats_enabled`, `set_output_prefix`,
    // `output_prefix()`, and `launch_aicpu_payload` live on
    // `DeviceRunnerBase`.

    /**
     * a5 `dep_gen` enablement setter, overriding the base no-op. Also arms the
     * loaded runtime's host-side graph capture, which a host-orch runtime uses
     * instead of the device collector. Defined in the .cpp so this header stays
     * free of the runtime-provided capture symbols.
     */
    void configure_dep_gen_retention(bool enabled, std::size_t budget_bytes) override;
    bool dep_gen_retains_runs() const override;
    int admit_dep_gen_run(
        const DfxRunConfig &dfx, uint64_t recording_key, simpler::dfx::runs::AdmissionRefusal *why = nullptr
    ) override;
    bool dep_gen_can_admit_joined_run(uint64_t recording_key) const override;
    uint64_t dep_gen_run_terminal_bank(uint64_t recording_key) const override;
    int open_dep_gen_run_terminal_banks(const DfxRunConfig &dfx) override;
    void install_dep_gen_credit_release_notifier(const std::function<void()> &notify) override;
    bool dep_gen_retained_runs_outstanding() const override;
    void withdraw_dep_gen_run(uint64_t recording_key) noexcept override;
    bool dep_gen_flush_retained(int timeout_ms, std::string *error) override;
    void dep_gen_finish_retained() override;

    // `upload_chip_callable_buffer`, `register_callable`,
    // `record_host_orch_callable`, `unregister_callable`, `has_callable`,
    // `bind_callable_to_runtime`, `aicpu_dlopen_count`, and
    // `host_dlopen_count` are inherited from `DeviceRunnerBase`.

    /**
     * Make the ACL context ready on the current thread.
     *
     * Acquires one ACL initialization and device reference per runner, then
     * binds the existing context on subsequent calls. This is the entry point for consumers that need
     * to call acl* / Hccl* APIs (for example the comm_hccl backend) but
     * intentionally do not want those modules to own ACL lifecycle themselves.
     *
     * Symmetric with finalize(): aclrtResetDevice + aclFinalizeReference run there.
     *
     * @param device_id  Device ID to bind on the current thread.
     * @return 0 on success, error code on failure.
     */
    int ensure_acl_ready(int device_id);

    int ensure_host_mapping_acl();
    rtContext_t host_mapping_context(int device) {
        return device >= 0 && device_id() == device && !execution_mode_latch().is_kernel() ? owned_context_ : nullptr;
    }
    /** Terminal Host last-use proof; keeps ACL mappings alive for explicit unregister. */
    int quiesce_host_uses();

    /**
     * Create a caller-owned aclrtStream for comm_* usage.
     *
     * Intended to back the ChipWorker Python wrapper's internal stream
     * ownership for distributed comm — callers pair it with
     * destroy_comm_stream() at teardown.  The ACL context must already be
     * ready on the calling thread (ensure_acl_ready()).
     *
     * @return aclrtStream pointer on success, NULL on failure.
     */
    void *create_comm_stream();

    /**
     * Destroy a stream previously returned by create_comm_stream().
     * Tolerates a nullptr stream (returns 0).
     *
     * @return 0 on success, error code on failure.
     */
    int destroy_comm_stream(void *stream);

private:
    bool owns_core_stream(const PreparedExecution &prepared) const {
        return prepared.stream_owner != nullptr || prepared.streams.aicore == stream_aicore_;
    }
    int run_stream_abort_error(const PreparedExecution &prepared) const;
    using FaultClock = std::chrono::steady_clock;
    CalendarFaultRecovery::Watch
    arm_calendar_fault(const PreparedExecution &prepared, DeviceFaultMonitor &monitor, DeviceTaskFaultWatch notice);
    bool retire_calendar_fault(PreparedExecution &prepared, bool blocking);
    bool calendar_fault_pending(const PreparedExecution &prepared, bool sdk_error = false);
    CalendarFaultRecovery::Outcome recover_calendar_fault(const CalendarFaultRecovery::Run &fault, int failure);
    int settle_calendar_fault(PreparedExecution &prepared, int sdk_rc);
    int wait_with_aicpu_fault_watch(PreparedExecution &prepared);
    static std::shared_ptr<SchedulerNotificationStorage>
    make_scheduler_notification_storage(void *context, SchedulerNotificationPurpose purpose);
    SchedulerNotificationCache scheduler_notifications_;
    int bind_current_thread(int device_id) override;
    int prepare_kernel_arch_context(rtStream_t control_stream) override;
    int release_arch_context_resources(bool abandon_device_resources) override;
    int release_arch_context_resources_with_outcome(
        bool abandon_device_resources, simpler::DeviceReleaseOutcome *outcome_out
    ) override;
    LaunchTransactionResult launch_execution_impl(PreparedExecution &prepared, LaunchPermit permit) override;
    int validate_core_swimlane_ring_size(uint32_t requested_mib) const override {
        return core_swimlane_runs_.validate_ring_size(requested_mib);
    }
    int start_core_swimlane_capture(PreparedExecution &prepared);
    bool core_swimlane_can_admit_joined_run() const override { return core_swimlane_runs_.can_admit(); }
    bool withdraw_core_swimlane_run(uint64_t recording_key) noexcept override;
    bool flush_core_swimlane_runs(int timeout_ms, std::string *error) override {
        return core_swimlane_runs_.flush(timeout_ms, error);
    }
    int launch_core_swimlane_payload(rtStream_t stream, const CoreSwimlaneConfigArgs &config);
    int warmup_core_swimlane_sampler(rtStream_t stream, LaunchProgressSink &sink);
    int stop_core_swimlane_session(void *ack);
    int close_core_swimlane_run(
        PreparedExecution &prepared, bool device_execution_complete, const DfxExecutionEndRecord *end
    ) noexcept;
    int teardown_collectors_after_run(PreparedExecution &prepared, bool device_execution_complete);

    int finalize_impl() override;

    // Most lifecycle state (device_id_, block_dim_, cores_per_blockdim_,
    // executor + dispatcher bytes, aicore_bin_handle_,
    // load_aicpu_op_, mem_alloc_, the three DeviceArenas + their cached
    // sizes, persistent AICPU/AICore streams, device_wall_*,
    // aicpu_runtime_registered_) is inherited from `DeviceRunnerBase`.

    // Group D state (`chip_callable_buffers_`, `callables_`,
    // `aicpu_seen_callable_ids_`, `aicpu_dlopen_total_`,
    // `host_dlopen_total_`) and inner struct types
    // (`ChipCallableBuffer`, `CallableState`) are
    // inherited from `DeviceRunnerBase`.

    // Shared collectors (`chip_swimlane_collector_`, `dump_collector_`,
    // `pmu_collector_`, `scope_stats_collector_`) live on `DeviceRunnerBase`.

    // dep_gen collector — captures orchestrator submit_task inputs for
    // offline replay. a5-specific (the base keeps dep_gen as a virtual hook).
    DepGenCollector dep_gen_collector_;
    CoreSwimlaneRetainedRuns core_swimlane_runs_;

    // `query_max_block_dim`, `validate_block_dim`, `ensure_aicpu_runtime_registered`,
    // `configure_aicore_op_timeout`, and `validate_active_callable` are inherited
    // (protected) from `DeviceRunnerBase`.

    int acquire_acl_init_reference();
    int acquire_acl_device(int device_id);
    int capture_owned_context(int device_id);
    int finalize_unbound() override;

    rtContext_t owned_context_{nullptr};
    bool acl_device_ref_{false};
    bool acl_init_ref_{false};
    std::mutex acl_init_mutex_;
    std::optional<bool> device_sweep_clean_;

    // Set true when an AICore launch/sync error (e.g. an op-timeout reaped by
    // STARS, surfaced as 507000/507018 at stream sync, or a 207001 launch
    // failure) left the device context in a sticky-error state that an
    // in-place drain could not clear. Once set, admission/enqueue fail fast
    // instead of cascading into the confusing downstream failures (halResMap rc=62 at
    // init_aicore_register_addresses, or rtMalloc 507899) that a poisoned
    // context produces. On a5 the poison survives a close()+soft-reset for the
    // life of the process (an in-process re-init fails with rtStreamCreate
    // 507899), but a *force* reset clears it: finalize() calls
    // force_reset_device() on this path so the next Worker re-inits clean in the
    // same process (see force_reset_device()). This flag drives admission and
    // recovery. See launch_execution() and recover_device_or_mark_unusable().
    // Admission and recovery execute on different host threads.
    std::atomic<bool> device_unusable_{false};
    int admit_program_streams(void *aicpu, void *aicore);
    int release_idle_stream_events(bool &released);
    int release_stream_admission_event();
    std::mutex stream_admission_mu_;
    bool default_streams_admitted_{false};
    aclrtEvent stream_admission_event_{nullptr};
    // A physical slot can be refilled before the original handle observes both SDK streams.
    RunStreamPairPool run_streams_{
        run_stream_ids_,
        [](void **stream) {
            return rtStreamCreate(stream, 0);
        },
        [this](void *stream) {
            if (!can_accept_run()) return static_cast<int>(PTO_RUNTIME_ERR_INVALID_STATE);
            return static_cast<int>(rtStreamDestroy(stream));
        },
        [this](void *aicpu, void *aicore) {
            return admit_program_streams(aicpu, aicore);
        },
        [](void *ctx) -> bool {
            return !static_cast<DeviceRunner *>(ctx)->can_accept_run();
        },
        this
    };
    // An aborted predecessor can strand successors waiting on its boundary.
    std::atomic<int> calendar_stream_abort_rc_{0};
    std::atomic<bool> skip_next_fatal_drain_{false};
    CalendarFaultRecovery calendar_faults_;
    // Order kernel enqueue against abort on any owned AICore stream.
    std::mutex calendar_submit_mu_;

    // Queue this run's own AICore boundary into the AICPU stream, ahead of the
    // AICPU boundary record that then covers the whole operator. The reservation
    // is taken by the caller, so a refusal costs only joinability; this is the
    // step that touches the stream, and its failure grades the run Partial.
    int queue_own_boundary_wait(PreparedExecution &prepared, rtStream_t aicpu_stream, void *core_done);

    // The successor's AICPU stream (caller stream when supplied) waits on the
    // predecessor's whole-operator boundary and records proof of consumption
    // before the entry fork. The two runs may use different streams.
    int queue_cross_run_wait(PreparedExecution &prepared, rtStream_t waiter_stream, LaunchProgressSink &sink);

    // Release execution-owned per-run resources. Idempotent so prepare rollback
    // and drain share one path. `launched` publishes the execution's terminal state,
    // which only a run that reached the streams may claim. Discharges the queued
    // waits naming this run's boundaries first, and reads the poison only after
    // that, because the discharge is what may raise it. Collectors are not
    // released here: their device resources belong to the worker's lifetime and
    // are released in finalize().
    void cleanup_execution(PreparedExecution &prepared, bool launched) noexcept;

    // Quarantine needs no current device; recovery may drain an owned device.
    // Both keep admission closed until owner recovery or terminal quarantine.
    void mark_device_unusable(int runtime_rc) override;
    void recover_device_or_mark_unusable(int aicore_rc) override;

    // Force-reset the card via aclrtResetDeviceForce to clear an op-timeout
    // sticky-error that the soft rtDeviceReset cannot (verified: a soft reset
    // + fresh in-process Worker.init still fails at rtStreamCreate 507899,
    // whereas a force reset lets the next init succeed in the same process).
    // Called from finalize() only on the device-poison path (device_unusable_).
    // Safe because onboard work always holds an exclusive task-submit lock on
    // the card (.claude/rules/running-onboard.md) and the reset is verified to
    // scope to this card only (does not disturb other devices). Returns 0 on
    // success, non-zero if the reset did not run or failed, so finalize() can
    // keep a still-poisoned card flagged instead of clearing device_unusable_
    // unconditionally.
    int force_reset_device();

    /**
     * Initialize performance profiling device buffers
     *
     * Allocates ChipSwimlaneSetupHeader and per-core/per-thread buffers on device;
     * caller publishes the device pointer via kernel_args.chip_swimlane_data_base
     * (AICPU reads it through get_platform_chip_swimlane_base()).
     *
     * @param runtime Runtime instance to configure
     * @param num_aicore Number of AICore instances
     * @param device_id Device ID
     * @return 0 on success, error code on failure
     */
    // Resident pools may still have device/retained-writer users. Storage
    // construction holds the execution claim, or native_run_mu_ with no active
    // claims during cold retention. It acquires no run bank and starts no readers.
    int prepare_collector_storage(const Runtime &runtime, PreparedExecution &prepared) override;
    // Bind the per-run terminal bank after storage preparation succeeds.
    int arm_collectors_for_run(const Runtime &runtime, PreparedExecution &prepared);

    /**
     * Commit this device's AICore register-address table on first use.
     *
     * Storage lives on DeviceRunnerBase and is released in finalize_common();
     * only the driver query is arch-specific, which is why this is not a base
     * method — a5 maps one register window per physical core, a2a3 two MMIO
     * pages selected by an AicoreRegKind.
     *
     * Guarded on the committed flag rather than the address: a failed
     * host-to-device copy whose rollback release also failed retains the address
     * for teardown, and that block is owned but unwritten. The retained address
     * is passed back in, which is what lets the driver entry reuse the block
     * instead of stranding it.
     *
     * Failure propagates. The AICPU handshake and the AICore PMU base both
     * dereference these addresses, so handing the device an uncommitted table
     * would deadlock the next task on a stream-sync timeout rather than fail the
     * prepare (see host_regs.cpp).
     */
    int ensure_aicore_reg_table();

    int init_chip_swimlane(
        int num_aicore, int aicpu_thread_num, int device_id, KernelArgsHelper &kernel_args,
        ChipSwimlaneLevel chip_swimlane_level
    );

    /**
     * Initialize args dump device buffers.
     *
     * @param runtime Runtime instance to configure
     * @param num_aicore Number of AICore instances (unused)
     * @param device_id Device ID for allocations
     * @return 0 on success, error code on failure
     */
    int
    init_args_dump(const Runtime &runtime, int device_id, KernelArgsHelper &kernel_args, DumpArgsLevel dump_args_level);

    /**
     * Initialize PMU profiling device buffers.
     *
     * Allocates a PmuDataHeader and one PmuBuffer per core on device, then
     * publishes the data-header pointer into kernel_args.pmu_data_base.
     * Signature matches a2a3 for cross-platform consistency.
     */
    // Shared enable flags (`enable_chip_swimlane_`, `enable_dump_args_`,
    // `enable_pmu_`, `enable_scope_stats_`, `chip_swimlane_level_`,
    // `pmu_event_type_`, `output_prefix_`) live on `DeviceRunnerBase`.
    //
    // dep_gen enablement is a5-specific (a2a3 carries its own copy).

    int query_aicpu_device_occupancy(simpler::a5::AicpuDeviceOccupancy &out, rtStream_t control_stream);
    int query_aicpu_topology(simpler::a5::AicpuTopology &out, rtStream_t control_stream);
    int acquire_aicpu_launch_state(
        std::shared_ptr<const simpler::a5::CachedAicpuLaunchState> &out, rtStream_t control_stream
    );
    std::mutex aicpu_topology_probe_mutex_;
    void *aicpu_topology_query_result_{nullptr};
    bool aicpu_topology_query_pending_{false};
    rtStream_t aicpu_topology_query_stream_{nullptr};
    void clear_aicpu_topology_cache();
    // Device-side occupancy, merged Host topology, and the derived AICPU launch
    // plan are immutable during one DeviceRunner attach/reset lifetime.
    // Synchronized via immutable shared_ptr snapshots + generation guard so
    // concurrent Program recovery cannot free cached vectors while another slot
    // reads them in prepare_execution(). Recovery, reset, and finalize clear it.
    simpler::a5::AicpuLaunchStateCache aicpu_launch_state_cache_;

    int init_pmu(int num_cores, int num_threads, int device_id, KernelArgsHelper &kernel_args);
    int init_scope_stats(int num_threads, int device_id, KernelArgsHelper &kernel_args);

    /**
     * Initialize dep_gen capture shared memory.
     *
     * Allocates a DepGenDataHeader + 1 DepGenBufferState + N DepGenBuffers,
     * stores the device pointer to the data header into
     * kernel_args.dep_gen_data_base.
     */
    int init_dep_gen(int num_threads, int device_id, KernelArgsHelper &kernel_args);

    // Emit the device-orchestration dep_gen graph, on both the success and the
    // error return of drain_execution: the device flushes its dep_gen buffers
    // during emergency_shutdown, so a failed run's graph is recoverable. Its own
    // reconcile is the completeness gate — see the definition.
    /**
     * Emit this run's dependency graph.
     *
     * `device_execution_complete` is the caller's own fence observation and the
     * whole of the completion proof: without it the retained path reads nothing
     * shared and publishes nothing.
     */
    void emit_device_dep_gen_graph(
        const DfxRunConfig &dfx, uint64_t recording_key, bool device_execution_complete, bool device_producers_stopped,
        const DfxExecutionEndRecord *end = nullptr
    );

    // Per-run collector teardown: stops mgmt + poll threads on every collector
    // whose init succeeded, in the only safe order (stop() joins mgmt before
    // poll). Idempotent — collectors that never initialized are skipped.
    // Does not release device memory; full release happens in finalize().
    /**
     * Release the diagnostics collectors' shared memory.
     *
     * Returns non-zero when a collector's own finalize reported a failure —
     * today only retained ArgsDump, whose last host sealing happens there,
     * after the caller's diagnostic flush has already run. A caller folds this
     * into its own rc only where no device error has been recorded: a device
     * failure is the more useful diagnosis and keeps priority.
     */
    int finalize_collectors(bool abandon_device_resources = false);
    bool terminal_backing_retained() const override;
};
