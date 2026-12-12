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
 * Onboard host `DeviceRunnerBase` — common base class for a2a3 and a5
 * onboard `DeviceRunner`s.
 *
 * This module owns the host-side state and methods that are identical
 * between the two onboard arches today:
 *   - The `MemoryAllocator` and the three `DeviceArena`s (gm heap, shared memory
 *     SM, runtime arena) backing the per-Worker pooled regions.
 *   - The trivial tensor-memory wrappers (`allocate_tensor`,
 *     `free_tensor`, `copy_*_device`).
 *   - The arena-pool accessors (`acquire_pooled_gm_heap`, etc.).
 *   - Device lifecycle: `bind_current_thread`, `attach_current_thread`,
 *     `adopt_borrowed_device`, `configure_aicore_op_timeout`,
 *     `ensure_device_initialized`,
 *     `ensure_aicpu_runtime_registered`, persistent AICPU/AICore streams,
 *     dispatcher/executor bytes, `LoadAicpuOp`, `KernelArgsHelper`.
 *   - block_dim resolution: `query_max_block_dim`, `resolve_block_dim`.
 *   - Debug: `print_handshake_results`, `create_thread`.
 *
 * Subclasses (`{a2a3,a5}::DeviceRunner`) add arch-specific state
 * (callable registry, profiling collectors, ACL/HCCL plumbing on a2a3,
 * `enable_*` flags) and the divergent methods (`prepare_execution`,
 * `launch_execution`, `poll_execution`, `drain_execution`, `finalize`,
 * `setup_static_arena`, the kernel launch /
 * chip-callable upload, the per-callable registration helpers, and the
 * per-diagnostic `init_*`).
 */

#pragma once
#include "host/aligned_image_storage.h"

#include <runtime/rt.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "arg_direction.h"
#include "call_config.h"
#include "callable.h"
#include "common/device_phase.h"
#include "common/device_run_result.h"
#include "common/dma_workspace.h"
#include "common/chip_swimlane_profiling.h"
#include "utils/device_arena.h"
#include "utils/retained_scheduler_storage.h"
#include "host/prepared_run_resources.h"
#include "host/scratch_pool.h"
#include "aicore_pmu_lease.h"
#include "device_phase_capture.h"
#include "device_runner_helpers.h"
#include "aicpu_loader/host/load_aicpu_op.h"
#include "host/arena_replacement_transaction.h"
#include "host/teardown_proof.h"
#include "host/workspace_staging.h"
#include "host/chip_swimlane_collector.h"
#include "host/diagnostic_credit_signal.h"
#include "host/device_fault_monitor.h"
#include "host/device_health_state.h"
#include "host/dfx_execution_coordinator.h"
#include "platform_comm/urma_run_lease.h"
#include "host/dfx_run_config.h"
#include "host/caller_device_buffers.h"
#include "host/child_memory_host_view.h"
#include "host/execution_mode_latch.h"
#include "host/host_phase_records.h"
#include "host/host_phase_run_state.h"
#include "host/kernel_entry_validation.h"
#include "host/kernel_execution_state.h"
#include "host/memory_allocator.h"
#include "host/reported_pool.h"
#include "host/auto_admission.h"
#include "host/run_resource_cost.h"
#include "host/run_resource_growth.h"
#include "host/workspace_manager.h"
#include "host/pmu_collector.h"
#include "host/queued_stream_waits.h"
#include "host/queued_wait_discharge.h"
#include "host/run_boundary_marks.h"
#include "host/run_evidence_retention.h"
#include "host/run_progress_slots.h"
#include "host/run_resource_slots.h"
#include "host/run_stream_pair.h"
#include "host/run_completion_fence.h"
#include "host/run_caller_order.h"
#include "host/teardown_recorder.h"
#include "host/run_outcome_decision.h"
#include "host/runtime_timeout_config.h"
#include "host/scope_stats_collector.h"
#include "host/args_dump_collector.h"
#include "host/host_graph_exporter.h"
#include "prepare_callable_common.h"
#include "runtime_c_api.h"
#include "native_run_execution.h"
#include "common/native_invocation_evidence.h"

// Actual submission backing, independent of a slot's next execution. The runner
// explicitly releases RTS allocations on its attached context; destruction of
// an arbitrary host reference is never device-completion proof.
struct PreparedSubmissionStorage {
    SlotPersistentArgs args;
    std::unique_ptr<RunCompletionFence> fence;
    std::unique_ptr<RunCallerOrder> caller_order;
    void *device_wall{nullptr};
};

enum class SchedulerStorageKind;
struct HostApi;  // common/host_api.h — fwd-declared to keep task_interface headers out

/**
 * Common base class for both a2a3 and a5 onboard `DeviceRunner`s.
 *
 * Ctor + dtor are `protected` so this class can only be used as a base;
 * direct instantiation and `delete` through a base pointer are both
 * compile errors. The arch subclass's `DeviceRunner` is what
 * `destroy_device_context` sees, so the non-virtual `~DeviceRunnerBase`
 * is safe — it never runs as a virtual base destructor.
 */
class DeviceRunnerBase {
    // #2267's late-read retention probe reads this run's completion fence and
    // result region directly, without the slot-gated poll/drain entries that
    // a successor's launch takes over. Fixture access only — nothing in the
    // product reaches these through the peer.
    friend class RunRetentionProbePeer;

public:
    // Public virtual dtor so the shared c_api can `delete` a polymorphic
    // `DeviceRunnerBase *` (the `destroy_device_context` entrypoint). Each
    // arch's `DeviceRunner` defaults this through the compiler-generated dtor.
    virtual ~DeviceRunnerBase() = default;
    DeviceRunnerBase(const DeviceRunnerBase &) = delete;
    DeviceRunnerBase &operator=(const DeviceRunnerBase &) = delete;
    DeviceRunnerBase(DeviceRunnerBase &&) = delete;
    DeviceRunnerBase &operator=(DeviceRunnerBase &&) = delete;

    /**
     * Claim the runner for one native execution. The opaque owner and
     * runner-owned timing and diagnostic state remain exclusive through
     * validation/finalize.
     *
     * `join` is null for every ordinary launch, and then the claim is refused
     * while any other run holds it. A non-null join is the caller's statement
     * that this run has been ordered behind the named predecessor on the device;
     * it is admitted only while that predecessor is the newest claim holder and
     * its recorded identity matches, so a second launched run is reachable
     * exclusively through the joined path.
     */
    bool try_acquire_native_run(
        const void *owner, const NativeRunIdentity &identity, LaunchPermit *permit, const NativeRunJoin *join = nullptr
    );
    void release_native_run(const void *owner);
    bool native_run_active() const;
    /** Cleanup-only terminal storage keeps this context alive for close retry. */
    virtual bool terminal_backing_retained() const {
        return dump_collector_.terminal_backing_retained() || pmu_collector_.terminal_backing_retained() ||
               scope_stats_collector_.terminal_backing_retained();
    }

    bool native_run_owned_by(const void *owner) const;
    /** How many runs currently hold the native execution claim. */
    size_t native_run_claim_count() const;
    /** How many stream waits queued on a run completion boundary are live. */
    size_t queued_boundary_wait_count() const;
    /**
     * Whether the predecessor a join names still has its whole-operator
     * boundary unfired, as observed now. Reports the query's own failure rather
     * than folding it into the answer.
     */
    int predecessor_boundary_unfired(const NativeRunJoin &join, bool *unfired) const;

    /**
     * Record this run's passive device-timestamp marker for one stream position.
     *
     * Adds no stream ordering and no device wait — see host/run_boundary_marks.h for the two
     * positions, why each latches its own recording run, and why a record failure is remembered
     * against the position instead of failing the run.
     */
    int mark_run_boundary(RunBoundaryMarks::Position position, const NativeRunIdentity &identity, void *stream);

    /**
     * What one position's marker says for one run, or unavailable with the reason.
     *
     * Call once that run's own completion has been established, which is where every caller reads
     * it: retrieval establishes the marker event's own completion first, a host-blocking step
     * bounded by the configured stream-synchronize timeout. Whether the reading belongs to the run
     * that asked is `RunBoundaryMarks`' decision, and it answers unavailable when it cannot tell.
     * Not `const` because a read advances the attribution state that keeps one run's reading from
     * being returned as another's.
     */
    RunBoundaryMarks::Mark run_boundary_mark(RunBoundaryMarks::Position position, const NativeRunIdentity &identity);

    /**
     * Whether every stream that could have recorded a boundary marker is proven retired.
     *
     * Asked at teardown, immediately before the markers would be destroyed: a stream that kept
     * its handle because its own destroy failed may still hold a queued record naming one of
     * them, and destroying an event in that state is the one thing the markers must not do. A
     * subclass that records markers answers from the pair it recorded them on; one that records
     * none has nothing to wait for. This is not about the bootstrap stream pair, which records no
     * markers and is destroyed later in the same teardown.
     */
    virtual bool marker_recording_streams_retired() const { return true; }

    /**
     * One successor's ordering observation, belonging to an exact pair.
     *
     * Both identities are carried because the claim is about a pair, and
     * `observed` is separate from `predecessor_unfired` so a failed query reads
     * as a failed query rather than as an absence of ordering.
     */
    struct JoinedLaunchRecord {
        NativeRunIdentity successor{};
        NativeRunIdentity predecessor{};
        /** The query returned an answer. False means `query_rc` says why not. */
        bool observed{false};
        /** The predecessor's whole-operator boundary had not fired. */
        bool predecessor_unfired{false};
        int query_rc{0};
    };

    /**
     * Record what the predecessor's whole-operator boundary read *after* this
     * successor's native submission completed successfully, and return it.
     *
     * This ordering is the whole point. A query taken before the submission
     * proves nothing — the boundary may fire in the window between the query
     * and the submission returning — whereas a not-ready read taken after a
     * submission that has already succeeded places the completed enqueue
     * strictly before the predecessor's completion. Only the not-ready case is
     * evidence; a fired boundary means the submission and the completion raced
     * and nothing is claimed, and a failed query is recorded as a failed query.
     *
     * Safe at that point, and only at that point: the successor holds a
     * committed reference on that boundary, so the event is alive and the
     * predecessor's fence cannot have retired the identity out from under the
     * read.
     */
    JoinedLaunchRecord note_joined_launch(const NativeRunJoin &join, const NativeRunIdentity &successor);
    /**
     * Whether that run's AICPU completion boundary is known to cover its whole
     * operator, which is what makes it something another run can be ordered
     * behind. False for every run launched without the construction, and false
     * once the run that published it ends.
     */
    bool has_whole_operator_boundary(const NativeRunIdentity &identity) const;

    /**
     * Reserve caller-owned native-run storage before binding starts. A
     * concurrent eager reservation requires the earlier reservations to own
     * execution claims. Completed cold capture preparations may coexist in distinct
     * granted slots; their retained owners protect backing before any bind
     * replaces it. This does not grant concurrent execution. A backend
     * that shares an arena bank must reject or defer incompatible preparation
     * before mutating that bank.
     */
    bool try_reserve_native_run(
        const void *owner, uint32_t pipeline_slot, uint32_t arena_bank, bool allow_prepared_successor,
        bool independent_preparation = false, const NativeRunIdentity &identity = {}
    );
    /** Publish preparation only after its backing owner and resource plan are complete. */
    void mark_native_run_prepared(const void *owner);
    void release_native_run_reservation(const void *owner);
    void release_native_run_observation(const void *owner);
    bool owns_native_run_observation(const void *owner) const;
    bool
    retire_run_workspace(uint32_t slot, uint64_t run_epoch, bool retain_host_outputs, void **retired_unmanaged_staging);
    bool native_runs_outstanding(bool include_caller_owners = true) const;
    bool has_retirable_predecessor(uint32_t preparing_slot) const;
    struct RunStreams;
    // Only fresh callable additions may ignore already-retired observer debt.
    bool fresh_callable_addition_allowed() const;
    void retain_framework_observation(const RunStreams &streams);
    int observe_framework_submissions(int *all_observed);

    /**
     * Whether a live reservation other than `owner`'s holds `arena_bank`.
     *
     * Two runs collide over the pooled device regions only when the slot lease
     * hands them the same bank, and that is a property of the contract rather
     * than of the depth: `pipeline_resource_slot` gives every slot its own bank
     * for a `DELIVERED` arena and bank 0 to all of them for a shared one. So
     * a successor whose bank differs cannot reach its predecessor's regions —
     * `setup_static_arena` only ever touches the bank it is given — while one
     * that shares a bank can grow or release regions the predecessor is
     * executing against. The prepare gate uses this to decide whether the
     * runtime's compatibility probe has to answer before the successor may
     * prepare concurrently.
     */
    bool arena_bank_shared_with_other_run(const void *owner, uint32_t arena_bank) const;

    /** One live native-run reservation, as a caller may read it outside the lock. */
    struct NativeRunReservationRow {
        const void *owner{nullptr};
        uint32_t pipeline_slot{0};
        uint32_t arena_bank{0};
        uint64_t run_epoch{0};
        bool holds_claim{false};
    };

    /**
     * Copy every live reservation into `rows`, and return how many were written.
     *
     * A snapshot rather than a view: the reservation table and the claim order
     * are read under the one mutex that guards them and nothing is retained, so
     * a caller may format the result — or ask for an arena base, which takes no
     * such lock — without holding it. `run_epoch` is 0 and `holds_claim` false
     * for a reservation whose run has not taken the execution claim, because the
     * identity is recorded with the claim rather than with the reservation.
     *
     * Writes at most `capacity` rows and allocates nothing, so the caller's
     * storage bounds the cost.
     */
    size_t snapshot_native_run_reservations(NativeRunReservationRow *rows, size_t capacity) const;

    /**
     * Committed bank-local GM heap base, or 0 while that bank has no committed
     * allocation. This excludes the context's fixed pooled heap;
     * pooled_heap_base() reports that shared allocation.
     */
    uint64_t arena_bank_gm_heap_base(uint32_t bank_id) const;

    /**
     * Retained temporary-buffer address held for one pipeline slot, or 0 while
     * that slot holds none. Two slots that have both staged arguments hold
     * distinct buffers; tests read this to prove the split is real.
     */
    uint64_t retained_temp_addr(uint32_t slot_id) const;

    /**
     * This context's execution identity, latched once by whichever init entry
     * constructs it. Every kernel-mode guard on the ACL-lifecycle and arena
     * paths keys on is_kernel(); `attach_current_thread` refuses outright on a
     * kernel latch, which is what keeps the program-mode entries and the
     * per-thread device bind off a borrowed device.
     */
    ExecutionModeLatch &execution_mode_latch() { return execution_mode_latch_; }
    const ExecutionModeLatch &execution_mode_latch() const { return execution_mode_latch_; }

    /** True only after simpler_init succeeds and before teardown begins. */
    bool program_initialized() const { return program_initialized_; }
    void set_program_initialized(bool initialized) { program_initialized_ = initialized; }
    const char *initialization_error() const {
        return initialization_error_.empty() ? nullptr : initialization_error_.c_str();
    }
    void clear_initialization_error() { initialization_error_.clear(); }

    /** Context-lifetime streams and events, live only in kernel mode. */
    KernelExecutionState &kernel_execution_state() { return kernel_exec_state_; }

    /**
     * Whether any kernel-context owner still holds a device resource: the
     * streams and events in `KernelExecutionState`, the per-run shared states, the loaded AICPU binary in
     * `LoadAicpuOp`, or a retained callable image in `chip_callable_buffers_`. An adopted device also retains the
     * context until shared native-run resources have closed. The destruction guard reads this aggregate: a close that
     * succeeded for some owners and failed for another is not a close.
     *
     * False on a program context: `chip_callable_buffers_` and the loader are
     * shared with program registration, and a program context resets its
     * device at finalize, which ends the generation its addresses and handles
     * belonged to.
     */
    bool kernel_resources_live() const {
        if (!execution_mode_latch_.is_kernel()) return false;
        // Only successful resource teardown clears the adopted device. This
        // also covers a failed release of native-run events or streams after
        // the cold-path owners below have already closed successfully.
        return device_id_ >= 0 || kernel_exec_state_.has_live_resources() || load_aicpu_op_.has_live_resources() ||
               !chip_callable_buffers_.empty();
    }

    /**
     * Whether a failed release of a callable image keeps its map entry as the
     * retained owner of the block.
     *
     * True only on a kernel context, the only one that can act on such an
     * entry: `kernel_resources_live()` refuses destruction while one exists,
     * and `finalize_common_impl` stops before `MemoryAllocator::finalize()` so
     * an explicit close retries the free. A program context erases the entry
     * even when the free fails — it resets its device at finalize, so a
     * retained entry would outlive the generation its address belonged to and
     * still answer the next generation's dedup lookup.
     */
    bool retains_failed_callable_release() const { return execution_mode_latch_.is_kernel(); }

    // Program attaches its owned device; kernel verifies the caller's current
    // device and RTS context without changing them. Also used for abandoning
    // an unlaunched run.
    int enter_run_thread();
    int validate_caller_stream(rtStream_t caller, bool reject_capture = false);
    // A borrowed environment must be current before resource mutation. An
    // owned environment has no caller binding to validate; enter_run_thread
    // performs its thread attachment before device work.
    int validate_current_context() const;
    int init_kernel_context(int device_id);
    int prepare_kernel_callable(int32_t callable_id);

    /** Allocate / free / copy on the per-Worker `MemoryAllocator` + CANN runtime. */
    void *allocate_tensor(std::size_t bytes);
    /** Total device HBM (bytes) currently committed by this runner's MemoryAllocator. */
    std::size_t committed_device_memory() const { return mem_alloc_.committed_bytes(); }

    /**
     * Whether a collector may hold a run past its own boundary.
     * Latched once at device init.
     *
     * Default false: every collector behaves exactly as it does today, each
     * artifact keeps its name and location, and `run()` returning still implies
     * the file is written.
     *
     * Both retaining collectors are configured in the same breath, because this
     * is the one point at which the choice is known and it is before their lazy
     * `initialize()`. PMU retention is independent of swimlane's: a run may
     * enable either or both.
     */
    void set_retain_runs(bool enabled) {
        chip_swimlane_collector_.configure_retained_runs(enabled, simpler::dfx::runs::kDefaultBudgetBytes);
        dump_collector_.configure_retained_runs(enabled, simpler::dfx::runs::kDefaultBudgetBytes);
        pmu_collector_.configure_retained_runs(enabled);
        scope_stats_collector_.configure_retained_runs(enabled, simpler::dfx::runs::kDefaultBudgetBytes);
        configure_dep_gen_retention(enabled, simpler::dfx::runs::kDefaultBudgetBytes);
        // A host-orchestrating runtime's graph is finished inside `prepare` and
        // never reaches a device collector, so it has an owner of its own.
        host_graph_exporter_.configure_retained_runs(enabled, simpler::dfx::runs::kDefaultBudgetBytes);
    }
    bool retains_runs() const {
        return chip_swimlane_collector_.retains_runs() || dump_collector_.retains_runs() ||
               pmu_collector_.retains_runs();
    }

    /**
     * Raise only the swimlane collector's retained-run capacity.
     *
     * The other five keep `dfx::runs::kMaxOpenEpochs`: their limits and their
     * fixed-budget formulas are approved at that figure, and nothing here has
     * examined what a third unpublished run would mean for any of them. The
     * collector itself decides whether the change is admissible and leaves
     * itself untouched when it is not.
     */
    bool set_retained_epoch_limit(size_t limit) { return chip_swimlane_collector_.set_retained_epoch_limit(limit); }

    /**
     * Size every per-run resource to the count of run-resource sets this
     * context was granted.
     *
     * The grant is the worker's, not this module's: the module declares what it
     * supports, and the worker decides how much of that this context uses. So
     * it arrives here once, before any run can name a set, and every per-set
     * resource is built to it in one step. Refused once a set is in service,
     * and refused for a count this runner cannot reach, so a caller never gets
     * a grant it would then index past.
     */
    bool set_run_resource_grant(size_t granted);

    /** How many run-resource sets this runner currently holds. */
    size_t run_resource_grant() const { return granted_run_resource_sets_; }

    /**
     * Publish every run closed up to now, then report.
     *
     * Returns 0 when each promised file exists; a published partial counts as
     * promised, and anything that left no file does not. The collector's writer
     * publishes on its own, so this is a barrier, not the only publisher.
     */
    int flush_diagnostics(int timeout_ms, std::string *error);

    /** Stop admitting runs and publish what is still retained. */
    void finish_retained_runs();

    int free_tensor(void *dev_ptr);
    int copy_to_device(void *dev_ptr, const void *host_ptr, std::size_t bytes);
    void configure_arena_initialization(uint32_t slot, bool enabled);
    int revalidate_reused_arena(uint32_t slot);
    void invalidate_arena_initialization() { prebuilt_runtime_arena_cache_.forget_initialization(); }
    int stage_launch_metadata(
        uint32_t pipeline_slot, const HostMetadataRegion *regions, size_t count,
        std::vector<HbgImageReference> *owner = nullptr
    );
    int copy_from_device(void *host_ptr, const void *dev_ptr, std::size_t bytes);

    /**
     * Allocate for a caller and record the allocation as theirs.
     *
     * The caller-facing mint. Separate from `allocate_tensor` because only what a caller minted may
     * be named by a run's arguments: this runner's own regions — workspace, retained temporaries,
     * arena banks — go through that one and stay unrecorded, so they cannot be borrowed.
     */
    void *allocate_caller_buffer(std::size_t bytes);

    bool external_buffer_borrows_live() const {
        return caller_device_buffers_.borrow_count(CallerDeviceBuffers::EXTERNAL_BORROW_MIN_ID) != 0;
    }

    /** Adopt one fresh caller allocation; the allocator owns storage only after a successful return. */
    int adopt_caller_buffer(
        void *base, size_t logical_bytes, size_t physical_bytes, MemoryAllocator::StorageReleaseFn release_storage,
        void *storage
    );

    /**
     * Release a caller's allocation, unless a run may still be using it.
     *
     * The caller keeps the right to free throughout; this only answers *now*. A refusal names the
     * borrow that is outstanding and changes nothing, so the caller retries once its run is done.
     *
     * @return 0 when the allocation is gone, `PTO_RUNTIME_ERR_INVALID_STATE` when a borrow still
     *         holds it, or the allocator error if storage release fails.
     */
    int free_caller_buffer(void *dev_ptr);

    /**
     * Take `identity`'s borrow over the caller allocations covering `spans`.
     *
     * All or nothing — see host/caller_device_buffers.h. A span that names no recorded caller
     * allocation is what makes this refuse, which is the proof-of-owner the joined path needs.
     */
    bool borrow_caller_buffers(uint64_t identity, const CallerDeviceBuffers::Span *spans, std::size_t count);

    /** Drop `identity`'s borrow, or keep it for good when its last consumer is unproven. */
    void release_caller_buffers(uint64_t identity, bool keep);

    bool register_domain_buffer_owner(
        uint64_t session, uint64_t allocation, const CallerDeviceBuffers::Span *spans, std::size_t count
    ) {
        return caller_device_buffers_.register_domain_owner(session, allocation, spans, count);
    }

    bool has_domain_buffer_owner(uint64_t session, uint64_t allocation) const {
        return caller_device_buffers_.has_domain_owner(session, allocation);
    }

    CallerDeviceBuffers::DomainReleaseStartStatus start_domain_session_release(uint64_t session) {
        return caller_device_buffers_.start_domain_session_release(session);
    }

    bool begin_domain_session_release(uint64_t session) {
        return caller_device_buffers_.begin_domain_session_release(session);
    }

    bool finish_domain_session_release(uint64_t session, int outcome) {
        if (outcome == SIMPLER_DOMAIN_RELEASE_DEFERRED)
            return caller_device_buffers_.defer_domain_session_release(session);
        if (outcome != SIMPLER_DOMAIN_RELEASE_CONFIRMED && outcome != SIMPLER_DOMAIN_RELEASE_UNCONFIRMED) return false;
        return caller_device_buffers_.finish_domain_session_release(
            session, outcome == SIMPLER_DOMAIN_RELEASE_CONFIRMED
        );
    }

    CallerDeviceBuffers::DomainReleaseStartStatus start_domain_buffer_release(uint64_t session, uint64_t allocation) {
        return caller_device_buffers_.start_domain_release(session, allocation);
    }

    bool begin_domain_buffer_release(uint64_t session, uint64_t allocation) {
        return caller_device_buffers_.begin_domain_release(session, allocation);
    }

    bool finish_domain_buffer_release(uint64_t session, uint64_t allocation, int outcome) {
        if (outcome == SIMPLER_DOMAIN_RELEASE_DEFERRED)
            return caller_device_buffers_.defer_domain_release(session, allocation);
        if (outcome == SIMPLER_DOMAIN_RELEASE_CONFIRMED)
            return caller_device_buffers_.finish_domain_release(session, allocation);
        if (outcome == SIMPLER_DOMAIN_RELEASE_UNCONFIRMED)
            return caller_device_buffers_.mark_domain_release_unconfirmed(session, allocation);
        return false;
    }

    /** Detach only the exact currently reserved capture carrier from its retained references. */
    bool retire_caller_buffer_carrier(const void *owner, const NativeRunIdentity &identity);

    /**
     * Declare which caller allocations `identity` produces; see host/caller_device_buffers.h.
     *
     * @return false when the statement could not be recorded, which the declaring run's bind has
     *         to treat as its own failure: an undeclared producer reads as no producer.
     */
    [[nodiscard]] bool declare_caller_buffer_writes(
        uint64_t identity, const CallerDeviceBuffers::Span *spans, std::size_t count,
        std::size_t *unresolved_out = nullptr
    ) {
        return caller_device_buffers_.declare_writes(identity, spans, count, unresolved_out);
    }

    /** Whether `[addr, addr + bytes)` has no readable content for `identity` yet. */
    bool caller_buffer_written_by_other_run(uint64_t identity, uint64_t addr, uint64_t bytes) const {
        return caller_device_buffers_.written_by_other_run(identity, addr, bytes);
    }

    /** The caller allocations this context has recorded, for teardown reporting and tests. */
    std::size_t caller_buffer_count() const { return caller_device_buffers_.caller_allocation_count(); }
    std::size_t caller_buffer_borrow_count() const { return caller_device_buffers_.borrow_count(); }
    std::size_t caller_buffer_retained_count() const { return caller_device_buffers_.retained_count(); }

    int device_memset(void *dev_ptr, int value, std::size_t bytes);
    void get_retained_temp_buffer(uint32_t pipeline_slot, void **addr, std::size_t *size);
    void set_retained_temp_buffer(uint32_t pipeline_slot, void *addr, std::size_t size);
    int acquire_graph_staging(uint32_t pipeline_slot, std::size_t bytes, std::size_t alignment, void **staging_out);
    void get_graph_staging(uint32_t pipeline_slot, void **addr, std::size_t *size);
    /**
     * Take this run's packed Graph section into the slot's launch package.
     *
     * The bytes are copied into the package the AICPU launch carries, and the
     * run's `KernelArgs` is stamped with the section's offset, length and
     * carrier. Nothing device-side is allocated, uploaded or freed: RTS copies
     * the package as part of the launch it already makes.
     *
     * @return 0 on success; PTO_RUNTIME_ERR_INVALID_ARGUMENT for a length the
     *         package cannot represent, PTO_RUNTIME_ERR_INTERNAL when the
     *         package could not be grown or no run is prepared on this slot
     */
    int publish_graph_section(
        uint32_t pipeline_slot, const void *bytes, std::size_t length, uint32_t *source_out, uint64_t *base_out
    );
    /**
     * Prepare slot-local initialization bytes and select a device destination.
     * Serialized launches share a capacity-fitting scratch destination.
     * Profiling storage remains private to the run through readback.
     */
    int acquire_scheduler_state_storage(
        uint32_t pipeline_slot, std::size_t bytes, std::size_t alignment, void **device_out, void **host_out,
        SchedulerStorageKind kind, std::shared_ptr<void> *sample_owner = nullptr
    );
    void submit_calendar_feedback(std::function<void()> feedback);
    virtual int
    acquire_scheduler_notifications(uint32_t, SchedulerNotificationPurpose, size_t, SchedulerDoneNotifications *) {
        return -1;
    }

    std::shared_ptr<void> get_orchestration_scratch(uint32_t slot) const {
        return slot < orchestration_scratch_.size() ? orchestration_scratch_[slot] : std::shared_ptr<void>{};
    }
    void set_orchestration_scratch(uint32_t slot, std::shared_ptr<void> scratch) {
        if (slot < orchestration_scratch_.size()) orchestration_scratch_[slot] = std::move(scratch);
    }
    std::shared_ptr<void> get_prepare_plan(uint32_t slot) const {
        return slot < prepare_plans_.size() ? prepare_plans_[slot] : std::shared_ptr<void>{};
    }
    void set_prepare_plan(uint32_t slot, uint64_t epoch, std::shared_ptr<void> plan) {
        if (slot >= auto_admission_.slots() || slot >= prepare_plans_.size()) return;
        auto_admission_.begin_plan(slot, epoch, AutoAdmissionState::Phase::Planned);
        auto_admission_.note_plan_stamped(slot);
        prepare_plans_[slot] = std::move(plan);
    }
    int acquire_sm_mirror(uint32_t pipeline_slot, std::size_t bytes, std::size_t alignment, void **addr_out);
    /**
     * Retain the host buffer a run assembles its device execution image in.
     *
     * Same retention contract as the shared-memory mirror above, and for the
     * same reason a run needs it: the publication that ships these bytes is a
     * separate step, so the source has to outlive the preparation that wrote
     * it rather than dying with the caller's frame.
     */
    int acquire_run_image_staging(
        uint32_t pipeline_slot, std::size_t bytes, std::size_t alignment, void **addr_out, size_t image_reference_count
    );
    int clear_temporary_buffer();

    /**
     * Record that this context wants workspace ownership management, and
     * optionally a finite byte limit, when it is initialized.
     *
     * Staging rather than installing: the execution mode this context will
     * hold is not latched yet, and management belongs only to a program
     * context. Allocates nothing, so a context that never installs is
     * untouched. `limit_bytes == 0` requests management with no limit.
     *
     * @return 0 on success; PTO_RUNTIME_ERR_INVALID_ARGUMENT for a second
     *         request, which never replaces the first one;
     *         PTO_RUNTIME_ERR_INVALID_STATE once management is installed
     */
    int stage_workspace_management(std::uint64_t limit_bytes);

    /**
     * Put the four workspace storage classes under this context's manager.
     *
     * Called by the program init entry after its mode latch and before
     * anything takes workspace memory, so every route that reaches that entry
     * is managed — including one that never asked. A staged limit is applied
     * here, which is the only thing a caller still influences.
     *
     * Idempotent: a context whose manager is already on returns 0 without
     * reconfiguring, because reconfiguring would discard the very records
     * (quarantined, release-unconfirmed) that exist for want of proof.
     *
     * @return 0 on success; PTO_RUNTIME_ERR_INVALID_STATE when the manager
     *         cannot be configured; PTO_RUNTIME_ERR_INVALID_ARGUMENT when a
     *         staged limit is refused
     */
    int install_staged_workspace();

    /** Forget a staging that never became an installation. */
    void clear_staged_workspace() noexcept;

    /**
     * What the last teardown of this context proved about its own completion.
     *
     * The rule itself is `teardown_proof.h`; these carry it on the runner that
     * the init entry and the cleanup share. `Proven` is about the host release
     * sequence — the device reset that follows it is attempted, not confirmed,
     * so it asserts nothing about a device generation.
     */
    TeardownProof teardown_proof() const noexcept { return teardown_proof_; }

    /** Record what this context's last teardown proved; see `context_lifecycle.h`. */
    void set_teardown_proof(TeardownProof proof) noexcept { teardown_proof_ = proof; }

    /** Mark this context's ownership state unproven. */
    void mark_teardown_unresolved() noexcept { teardown_proof_ = TeardownProof::Unresolved; }

    using RetainedStagingBytes = size_t (*)(const ChipStorageTaskArgs *, const ArgDirection *, size_t);

    /**
     * Release obsolete workspace generations whose consumers have all
     * finished, and compact fully released ledger records. A nonzero staging
     * request may retain one exact match if the slot lacks an idle block
     * large enough for the next bind.
     *
     * The caller must have attached this thread to the device: the releases
     * are device calls. A no-op on an unmanaged context and when the ledger
     * has nothing reclaimable.
     */
    int reclaim_workspace_obsolete(
        uint32_t staging_slot = 0, const ChipStorageTaskArgs *args = nullptr, int32_t callable_id = -1,
        RetainedStagingBytes retained_staging_bytes = nullptr
    );

    /**
     * Fill one workspace report. False when this context is not managed.
     *
     * Management, not a budget: a managed context with no finite limit still
     * has a report, and says so through `budget_enforced == 0`.
     */
    bool workspace_report(SimplerWorkspaceReport *out) const;

    /** Whether this context's workspace regions have an owner. */
    bool workspace_enabled() const { return workspace_.enabled(); }

    /**
     * Let this context size its own concurrency from the resources it proves.
     *
     * Requested once, before anything is prepared, by a context whose caller
     * configured no depth and no budget. An explicitly configured context, a
     * borrowed one and a simulated one never ask, and every admission figure
     * below then reports what it reported before.
     */
    void enable_automatic_admission() { auto_admission_.configure(granted_run_resource_sets_); }

    bool automatic_admission_enabled() const { return auto_admission_.enabled(); }

    /**
     * Run-resource sets this context can report it is able to hold.
     *
     * The proven prefix plus one exploratory set while no growth is in flight,
     * capped by the identity directory the caller sized. One until a run has
     * completed its resource commit, so nothing is admitted on the strength of
     * a slot that has demonstrated nothing.
     */
    uint32_t admissible_run_resource_sets() const {
        if (!auto_admission_.enabled()) return static_cast<uint32_t>(granted_run_resource_sets_);
        return auto_admission_.affordable_sets(static_cast<uint32_t>(granted_run_resource_sets_));
    }

    /**
     * What the last preparation retained on `pipeline_slot` committed.
     *
     * Zero until a preparation has retained its resources on the slot since the
     * grant was installed, and after an explicit proof withdrawal. This is the
     * figure `note_run_resources_proven` hands to admission, not a live
     * footprint.
     */
    RunResourceCost run_resource_cost(uint32_t pipeline_slot) const {
        const RunResourceCost *cost = run_resource_costs_.find(pipeline_slot);
        return cost != nullptr ? *cost : RunResourceCost{};
    }

    /**
     * Give up every resource a saved plan still holds, at whatever stage it
     * reached, and forget it.
     *
     * The one path every abandonment uses — a caller's, a close, a poison —
     * because a plan that waited owns things an unprepared run does not: its
     * input staging reference, its growth permission, and whatever its
     * in-flight transaction had staged. Refuses rather than guessing when the
     * run could still have reached the device, since releasing a borrow then
     * would hand back pages device work may still name.
     *
     * Idempotent: a second call for a slot whose plan is gone, or for an epoch
     * that no longer owns it, reports success and does nothing.
     *
     * @return 0 when the slot holds no plan for this epoch afterwards
     */
    // Called only after native reservation proves exclusive ownership of slot.
    void adopt_run_plan_attempt(uint32_t pipeline_slot, std::uint64_t run_epoch, bool retain_fixed_plan);
    int abort_run_plan(uint32_t pipeline_slot, std::uint64_t run_epoch);

    /**
     * Give back what one prepare attempt took under its own identity, keeping
     * the slot's saved plan for the attempt that continues it.
     *
     * The wait path's counterpart to `abort_run_plan`: a retry takes its own
     * claims and its own input-staging reference under its own identity, so the
     * attempt that stood down must hand its back. The plan, the wait set it
     * captured and the growth permission it holds all stay.
     */
    void release_plan_epoch_refs(uint32_t pipeline_slot, std::uint64_t run_epoch);

    /** Withdraw a slot's resource proof. */
    void clear_run_resource_proof(uint32_t pipeline_slot) {
        auto_admission_.clear_proven(pipeline_slot);
        if (RunResourceCost *cost = run_resource_costs_.find(pipeline_slot); cost != nullptr) *cost = RunResourceCost{};
    }

    /**
     * Return the storage of every run-resource set nothing can reach, so a
     * refused growth can ask again against what they held.
     *
     * The step between a refusal and its one retry. `reclaim_obsolete` alone
     * releases only generations a region has *replaced*, and deliberately keeps
     * a set's idle current backing so the next same-sized run reuses it — so
     * without this a request fails beside storage it could have had: a set
     * cached by an earlier run, with no consumer left, that no reclamation will
     * ever offer.
     *
     * The decision is `RunResourceGrowth::trim_idle_sets`, which this reaches
     * through `RunResourceEndpointView`; what this adds is the runner's own
     * state — which slots and banks live runs hold, where each slot's staging
     * is, and what each bank's regions are.
     *
     * @return sets whose storage was detached
     */
    std::size_t trim_idle_run_resources(uint32_t requesting_slot);

    /**
     * One growth attempt, then the trim and the reclaim, then exactly one more.
     *
     * `attempt` is the caller's own allocation — a staging acquire or a whole
     * bank's staged transaction — reported as served, refused, or refused by a
     * degraded ledger. `rollback_before_retry` is for an attempt that stages
     * storage it must hand back before the trim can see it.
     */
    GrowthAttempt grow_with_one_retry(
        uint32_t requesting_slot, bool rollback_before_retry, GrowthAttempt (*attempt)(void *ctx), void *ctx
    );

    /**
     * Record that a run on this slot completed its resource commit.
     *
     * The slot becomes an admission target and the context's growth permission
     * goes back. Called on the success path only, and the plan's own saved
     * state ends with it: from here the run owns its resources as a prepared
     * run, not as a plan that might still resume.
     */
    void note_run_resources_proven(uint32_t pipeline_slot, std::uint64_t run_epoch);

    /**
     * Report one run fact at the boundary that produced it.
     *
     * Called from the run phase entries, never derived from a phase word or
     * from the code a caller received.
     */
    void note_workspace_run_fact(const NativeRunIdentity &identity, WorkspaceManager::RunFact fact);

    /**
     * Name the consumer region this thread's next workspace request serves.
     *
     * The arena allocation callback receives only a byte count, so the setup
     * driving it announces each region just before that region's backing is
     * staged. A block belongs to exactly one region, which is what stops a
     * growing GM heap from being handed the block a still-attached
     * shared-memory region is published at.
     */
    static void set_workspace_plan_region(const WorkspaceManager::RegionKey &region) noexcept;

    /** Publish what the named region is published at right now. */
    static void set_workspace_plan_region_backing(void *backing) noexcept;

    /** Raw backing of one region of one arena bank, or null while uncommitted. */
    void *arena_region_backing(uint32_t bank_id, std::size_t region_index) const;
    static WorkspaceManager::RegionKey workspace_plan_region() noexcept;

    struct WorkspacePrepareState {
        std::uint64_t epoch{0};
        uint32_t pipeline_slot{0};
        WorkspaceManager::RegionKey region{};
        void *region_backing{nullptr};
        WorkspaceManager::AcquireRefusal last_refusal{WorkspaceManager::AcquireRefusal::None};
    };

    // Owns temporary prepare state and its claim ledger through catch cleanup.
    // Destruction restores selectors and frees the ledger, but does not release
    // workspace blocks. The prepare success/failure paths commit or roll back
    // claims explicitly before this scope ends.
    class PrepareWorkspaceScope {
    public:
        explicit PrepareWorkspaceScope(uint32_t pipeline_slot = 0, std::uint64_t run_epoch = 0);
        ~PrepareWorkspaceScope();
        // Assign after native-run admission, before callbacks acquire workspace.
        void set_run_identity(uint32_t pipeline_slot, std::uint64_t run_epoch) noexcept;
        PrepareWorkspaceScope(const PrepareWorkspaceScope &) = delete;
        PrepareWorkspaceScope &operator=(const PrepareWorkspaceScope &) = delete;

    private:
        WorkspacePrepareState state_;
        WorkspacePrepareState *previous_;
        AutoAdmissionState::ClaimScope claims_;
    };

    /** Runs still holding workspace whose completion a caller can still prove. */
    std::uint32_t workspace_live_consumers() const { return workspace_.live_drainable_consumers(); }

    /**
     * Acquire this slot's retained temporary staging buffer.
     *
     * Managed contexts answer from the ledger; unmanaged ones allocate exactly
     * as `RetainedTempBump` did on its own. Either way the slot ends up naming
     * the returned block on success. Under pressure, a managed slot can
     * release its idle, undersized backing before retrying.
     *
     * @return 0 on success, non-zero when no block of `bytes` could be had
     */
    int acquire_retained_temp(uint32_t pipeline_slot, std::size_t bytes, void **addr_out, std::size_t *size_out);
    int acquire_split_staging(
        uint32_t slot, std::size_t input_bytes, std::size_t retained_bytes, void **input, void **retained
    );
    /**
     * Map a device buffer into the host address space and return a
     * host-readable VA (or nullptr on failure); the paired unregister releases
     * it. The returned VA may differ from dev_ptr, so callers must use it, not
     * dev_ptr, for host access. Register/unregister must be paired (unregister
     * before free_tensor). On a2a3 onboard this wraps
     * halHostRegister(DEV_SVM_MAP_HOST); a5 onboard has no host-map path and
     * uses the base default. Base default: unsupported (returns nullptr /
     * no-op); a2a3 overrides.
     */
    virtual void *register_device_memory_to_host(void *dev_ptr, std::size_t bytes) {
        (void)dev_ptr;
        (void)bytes;
        return nullptr;
    }
    /**
     * Release a mapping established above.
     *
     * @return 0 once the range is no longer mapped into this process, non-zero
     *         when it still is. A caller that owns the storage must keep it: the
     *         mapping covers the whole allocation, so releasing the bytes behind
     *         one would hand a live host address to the next allocation.
     */
    virtual int unregister_device_memory_from_host(void *dev_ptr) {
        (void)dev_ptr;
        return 0;
    }

    /**
     * Host view of a child-memory address for a host-side orchestrator, with
     * the mapping owned by this runner rather than by the caller.
     *
     * The mapping covers the whole tracked allocation containing `dev_ptr` —
     * that is the unit `free_tensor` invalidates, and several tensors or views
     * inside one child buffer then share it. Established on the first request
     * and kept until that allocation is freed, because establishing one costs
     * ~5.2 µs plus ~7.0 ms/GiB and a bind would otherwise pay it every run
     * (docs/investigations/2026-09-hbg-per-run-host-view-rebuild.md).
     *
     * @return a host address carrying `dev_ptr`'s offset within the allocation,
     *         or nullptr when `dev_ptr` is not inside a tracked allocation, or
     *         this backend has no host-map path (a5 onboard), or the platform
     *         refused the mapping (issue #1531).
     */
    void *acquire_child_memory_host_view(void *dev_ptr, std::size_t bytes);

    /**
     * Unregister every child-memory mapping still held.
     *
     * Runs before `mem_alloc_.finalize()`, which frees the allocations these
     * map: past that point the pages are gone and the mapping cannot be named.
     */
    void release_child_memory_host_views();

    /**
     * Unregister the one mapping over `alloc_base`, if it has one.
     *
     * The record is dropped only once the platform confirms the range is
     * unmapped, so a failure leaves this runner still naming the mapping it
     * still holds instead of forgetting it.
     *
     * @return 0 when `alloc_base` is no longer mapped into this process —
     *         including the common case of never having been mapped
     */
    int drop_child_memory_host_view(void *alloc_base);

    /**
     * Commit the three per-Worker pooled regions (GM heap, shared
     * shared memory, runtime arena) as three independent
     * device allocations. Must be called before any `acquire_pooled_*`.
     * Idempotent on identical (or smaller) sizes; an equal-or-smaller
     * follow-up request leaves the arena untouched. A region asked for 0 bytes
     * stays uncommitted, which is the shape hbg uses for its shared memory —
     * it calls `(heap_bytes, 0, device_arena_bytes)`, so its runtime arena
     * carries bytes like trb's does.
     *
     * A region that must grow is replaced through a staged transaction: every
     * replacement is allocated before any of them is installed, so a failed
     * allocation leaves each region with the base and capacity this call found
     * — including a region whose request was 0, whose release is deferred to
     * publication for the same reason. The call still fails, and the caller
     * that asked for the larger layout does not proceed on the old capacity.
     *
     * The transaction holds a growing region's old and new backing at the same
     * time, so it can be refused where a free-first sequence would have fitted.
     *
     * @return 0 on success, -1 on failure.
     */
    int setup_static_arena(
        uint32_t pipeline_slot, RegionBanks banks, bool pooled_heap, size_t gm_heap_size, size_t gm_sm_size,
        size_t runtime_arena_size, bool shared_runtime_arena = false
    );
    int setup_static_arena(RegionBanks banks, size_t gm_heap_size, size_t gm_sm_size, size_t runtime_arena_size) {
        return setup_static_arena(0, banks, false, gm_heap_size, gm_sm_size, runtime_arena_size);
    }
    int setup_static_arena(uint32_t arena_bank, size_t gm_heap_size, size_t gm_sm_size, size_t runtime_arena_size) {
        return setup_static_arena(
            0, RegionBanks{arena_bank, arena_bank, arena_bank}, false, gm_heap_size, gm_sm_size, runtime_arena_size
        );
    }

    /**
     * Return the pooled GM heap / shared memory / runtime arena base pointer of the
     * selected arena bank. `setup_static_arena` (arch subclass) must have
     * already committed the relevant region on that bank; otherwise returns
     * nullptr.
     *
     * Which regions carry bytes is the caller's shape, and the two runtimes
     * differ. trb commits all three. hbg calls
     * `setup_static_arena(heap_bytes, 0, device_arena_bytes)`, so its shared
     * memory stays uncommitted and `acquire_pooled_gm_sm` returns nullptr for
     * it, while its runtime arena is committed and is a region it acquires.
     */
    void *acquire_pooled_gm_heap(uint32_t pipeline_slot, uint32_t arena_bank);
    void *acquire_pooled_gm_heap(uint32_t arena_bank) { return acquire_pooled_gm_heap(0, arena_bank); }
    void *acquire_pooled_gm_sm(uint32_t arena_bank);
    void *acquire_pooled_runtime_arena(uint32_t arena_bank);
    /** The fixed pooled heap base, or nullptr when unpooled. */
    void *pooled_heap_base() const { return heap_pool_ ? heap_pool_->current_base() : nullptr; }
    /** The pooled heap pinned by this prepared run, or nullptr before publication. */
    void *prepared_heap_base(uint32_t pipeline_slot, uint64_t run_epoch) const;
    /** Release a pooled heap lease that no prepared resource took ownership of. */
    void release_heap_lease(uint32_t pipeline_slot);
    /** Hand the context heap block back to the workspace ledger. */
    void on_heap_released(void *raw);
    bool lookup_prebuilt_runtime_arena_cache(
        uint32_t arena_bank, uint64_t hash, const void *key_data, size_t key_size, void **gm_heap_base, void **sm_base,
        void **runtime_arena_base, size_t *runtime_off, const void **image_data, size_t *image_size
    ) const;
    void mark_prebuilt_runtime_arena_cached(
        uint32_t arena_bank, uint64_t hash, const void *key_data, size_t key_size, void *gm_heap_base, void *sm_base,
        void *runtime_arena_base, size_t runtime_off, const void *image_data, size_t image_size
    );

    /**
     * Create a thread bound to this device. The default uses rtSetDevice on
     * entry. An A5 owned runner binds its retained context instead.
     */
    virtual std::thread create_thread(std::function<void()> fn);

    /**
     * Bind the current host thread and adopt the device for a program
     * context: on the first call it also resolves the timeout config, writes
     * the card's op-execute watchdog, and records device_id_.
     *
     * Required before host-side runtime initialization may allocate or free
     * device memory on the current thread. Refuses with
     * PTO_RUNTIME_ERR_INVALID_STATE on a context latched to kernel mode, which
     * owns neither the bind nor the watchdog.
     *
     * @param device_id  Device ID (0-15)
     * @return 0 on success, error code on failure.
     */
    int attach_current_thread(int device_id);
    /**
     * Record which device a kernel-mode context runs on. Takes no device side
     * effect: the caller already holds the device current, so this neither
     * binds the thread nor touches the card's op-execute watchdog. Requires
     * the execution-mode latch to already read kernel.
     */
    int adopt_borrowed_device(int device_id);

    /**
     * Ensure the execution environment is usable on the calling thread.
     * Program mode attaches the thread and initializes missing resources;
     * kernel mode only validates the borrowed context and completed cold init.
     *
     * @return 0 on success, error code on failure.
     */
    int ensure_device_initialized();

    /**
     * Print handshake results from device. Reads the per-core
     * `Handshake` array out of device memory and logs it at DEBUG. Must
     * be called after `drain_execution()` and before `finalize()`.
     *
     * `worker_count` is the run's own core count, not the runner's: with two
     * runs in flight the runner-wide count describes whichever launched last,
     * and sizing this read from it would read a run's handshake region at
     * another run's width. Runs of different shapes are therefore fine.
     */
    void print_handshake_results(const KernelArgsHelper &kernel_args, int worker_count);

    /**
     * Take ownership of the AICPU + AICore executor binaries. Called
     * once by simpler_init at ChipWorker::init time; subsequent
     * enqueue invocations read from `aicpu_so_binary_` /
     * `aicore_kernel_binary_`.
     */
    void set_executors(std::vector<uint8_t> aicpu_so_binary, std::vector<uint8_t> aicore_kernel_binary) {
        aicpu_so_binary_ = std::move(aicpu_so_binary);
        aicore_kernel_binary_ = std::move(aicore_kernel_binary);
    }

    /**
     * Take ownership of the dispatcher SO bytes. Called by simpler_init
     * when the caller provided a dispatcher path; the eager
     * `ensure_device_initialized()` in simpler_init hands the buffer to
     * `LoadAicpuOp::BootstrapDispatcher` at init time. Leaving this
     * unset (empty buffer) makes `ensure_aicpu_runtime_registered()` fail with a
     * clear message — callers that drive `_ChipWorker.init` directly
     * without a dispatcher path get a deterministic error at
     * `simpler_init` time rather than a confusing dladdr-derived path.
     */
    void set_dispatcher_binary(std::vector<uint8_t> dispatcher_so_binary) {
        dispatcher_so_binary_ = std::move(dispatcher_so_binary);
    }

    /**
     * Record this Worker's async-DMA request. Called by simpler_init before its
     * `ensure_device_initialized()`, which is where the request is acted on —
     * the workspace has to exist before the one-shot `simpler_aicpu_init` launch
     * that publishes its addresses.
     *
     * `enable_sdma` opts into the SDMA workspace; every other engine
     * `dma_workspace_supported_mask()` names is provisioned regardless. SDMA is
     * declinable because its workspace cannot be obtained without also creating
     * 48 CP-process STARS streams, which halves this Worker's post-fault reset
     * budget. Opting in where SDMA is unsupported fails device init.
     *
     * `sdma_warmup_binary` is the vector-only ELF that walks the SDMA control
     * path once per channel once the workspace is live. An empty buffer only
     * costs first-call latency.
     */
    void set_dma_workspace_request(bool enable_sdma, std::vector<uint8_t> sdma_warmup_binary) {
        sdma_requested_ = enable_sdma;
        sdma_warmup_binary_ = std::move(sdma_warmup_binary);
    }

    /** Which device this context is on; -1 until an init entry adopts one. */
    int device_id() const { return device_id_; }

    /**
     * One run's device-timing readback, owned by that run's pipeline slot.
     *
     * Every field here is a *result of one execution*, so it must survive until
     * that run's finalize has emitted it. Keeping them on the runner instead
     * would let a successor's drain overwrite a predecessor's unread values —
     * silently, because nothing reads a generation. `device_id` and `sys_cnt_hz`
     * travel with the result rather than being read off the runner at emit time,
     * so the emitted bounds always name the device they were stamped on.
     */
    struct DeviceRunTiming {
        uint64_t wall_ns{0};
        uint64_t aicore_wall_ns{0};
        uint64_t aicore_start_cycle{0};
        uint64_t aicore_end_cycle{0};
        uint64_t phase_ns[NUM_AICPU_PHASES]{};
        uint64_t phase_start_ns[NUM_AICPU_PHASES]{};
        uint64_t task_slot_dispatch_ns[NUM_TASK_TIMING_SLOTS]{};
        uint64_t task_slot_finish_ns[NUM_TASK_TIMING_SLOTS]{};
        uint64_t run_wall_start_cycles{0};
        uint64_t run_wall_end_cycles{0};
        uint64_t sys_cnt_hz{0};
        int device_id{-1};
    };

    /**
     * This slot's last completed run's device timing. Physical retirement reads
     * and emits it before releasing the execution slot; a late observer does
     * not consume the successor's timing. Returns a zeroed record before the
     * slot has run, or when capture is off.
     */
    const DeviceRunTiming &device_run_timing(uint32_t pipeline_slot) const;

    /**
     * Mark this slot's timing result consumed, so the slot may be armed again.
     * Physical retirement consumes timing before slot reuse; finalization
     * consumes it only when execution resources have not already retired.
     * Preparation refuses to overwrite an armed slot.
     */
    void release_device_run_timing(uint32_t pipeline_slot);

    /**
     * Device-side wall (ns) of the run that last used `pipeline_slot`,
     * written by the platform AICPU entry. Returns 0 before that slot has
     * completed a run. Independent of any profiling / swimlane subsystem.
     */
    uint64_t last_device_wall_ns(uint32_t pipeline_slot) const { return device_run_timing(pipeline_slot).wall_ns; }

    /**
     * Per-phase AICPU wall (ns) for that slot's run, reduced across threads as
     * max(end) - min(start). Returns 0 for a phase that was never stamped
     * (e.g. a platform whose AICPU does not emit that phase).
     * AicpuPhase::RunWall aliases last_device_wall_ns(). Used by the host to
     * emit device-phase trace markers; see simpler_run in c_api_shared.
     */
    uint64_t last_device_phase_ns(uint32_t pipeline_slot, AicpuPhase phase) const {
        return device_run_timing(pipeline_slot).phase_ns[static_cast<int>(phase)];
    }

    /**
     * Per-phase start offset (ns) on a common device-clock timeline shared by
     * all sub-phases of the run (origin = the earliest sub-phase start). Lets
     * the host emit each device span with a device-domain `ts` so the
     * orchestrator/scheduler windows are comparable (their union is the
     * "Effective" window) and the sub-phases nest correctly. 0 for RunWall (the
     * origin) and for any phase never stamped.
     */
    uint64_t last_device_phase_start_ns(uint32_t pipeline_slot, AicpuPhase phase) const {
        return device_run_timing(pipeline_slot).phase_start_ns[static_cast<int>(phase)];
    }

    /**
     * RunWall's raw device-clock bounds in `get_sys_cnt_aicpu()` ticks —
     * `min_start` and `max_end` across threads, unconverted and not rebased on
     * this run's origin. That counter is CNTVCT_EL0 rescaled into the
     * PLATFORM_PROF_SYS_CNT_FREQ unit, so it is a monotone function of a
     * free-running counter that is never reset per run: these ticks stay
     * comparable **across runs on one device within one counter epoch** — which
     * is what makes the interval between one run's device end and the next
     * run's device start computable. Difference the ticks first and convert
     * afterwards against the record's own `sys_cnt_hz` (the unit they are
     * already in, not `cntfrq_el0`); converting each bound first would round
     * both ends of a sub-microsecond gap away. Not comparable to the host
     * clock. Both 0 when unstamped or capture is off.
     */
    uint64_t last_device_run_wall_start_cycles(uint32_t pipeline_slot) const {
        return device_run_timing(pipeline_slot).run_wall_start_cycles;
    }
    uint64_t last_device_run_wall_end_cycles(uint32_t pipeline_slot) const {
        return device_run_timing(pipeline_slot).run_wall_end_cycles;
    }

    /** Tick rate the two bounds above are expressed in (50 MHz a2a3, 1 GHz a5). */
    static uint64_t device_sys_cnt_frequency_hz() { return PLATFORM_PROF_SYS_CNT_FREQ; }

    /**
     * This slot's last run's device-published result payload, or `nullptr` when
     * that run published none.
     *
     * `run_epoch` is the epoch of the run whose result is wanted: a region still
     * holding an earlier run's epoch is reported as absent rather than returned,
     * so a caller cannot read a predecessor's payload as this run's. `*bytes_out`
     * receives the published length.
     *
     * Absent carries no verdict. A producer attaches a payload only to a
     * failure, so a successful run, a run that reported no detail and a run
     * that never reached its publish point — one the op-execute watchdog
     * reaped, say — all read as absent here. This payload and the cached terminal
     * describe diagnostic claims; the explicit stream observer supplies the
     * execution verdict. Shared device state may already belong to a successor.
     */
    const uint8_t *device_run_result(uint32_t pipeline_slot, uint64_t run_epoch, size_t *bytes_out) const;

    /**
     * Copy this slot's result region into the host-side copy `device_run_result`
     * and `device_run_terminal` read. Public wait/finalize requests this only
     * for error detail after the stream observer fails. The live call retains
     * its original result allocation independently of execution-slot reuse.
     * The observer must retain that allocation until the transfer returns.
     *
     * Once a read is cached for an epoch, later calls reuse its bytes and
     * transfer status. A failure-only probe can run before the streams drain.
     * It caches only a failure published for this epoch and leaves an
     * unsuccessful transfer or any other live snapshot uncached.
     *
     * Leaves the host copy empty when there is no region or the copy fails; a
     * failed copy on an ordinary read is recorded as undecided. A slot with
     * no region records no attempt.
     *
     * Returns the status the transfer itself reported for this run: zero when
     * the bytes landed, when there was no region, and when no read is owned
     * here. A non-zero answer is an error this host thread has already
     * observed from the SDK. When the status is cached, later calls return
     * that same value. Pair it with
     * `device_run_result_read_status` rather than reading zero as proof a
     * transfer happened.
     */
    int read_device_run_result(uint32_t pipeline_slot, uint64_t run_epoch, bool failure_only = false);
    int release_device_run_result(uint32_t pipeline_slot, uint64_t run_epoch, bool last_use_proved);

    /**
     * What this slot's cached region says about the run whose epoch is
     * `run_epoch`: succeeded, failed with the runtime's own signed code, or
     * undecided with the reason.
     *
     * This interprets the cached record, not the explicit stream verdict. It
     * does not say the device is healthy or the resources are retirable — a device
     * can publish a failure and keep tearing down. Quiescence comes from the
     * run's completion boundaries and its outstanding wait references.
     */
    DeviceRunTerminal device_run_terminal(uint32_t pipeline_slot, uint64_t run_epoch) const;

    /**
     * Which of the three read states this slot holds for `run_epoch`.
     *
     * The three answers are distinct evidence, which is why the caller gets
     * them rather than a bool: a read that never happened, a copy that failed,
     * and a copy that succeeded onto a region no run published into all leave
     * the same empty bytes behind. A slot holding no region is the first of
     * those, not the second — nothing was copied, so nothing was lost.
     */
    RunRecordRead device_run_result_read_status(uint32_t pipeline_slot, uint64_t run_epoch) const;
    int request_peer_cancel(uint32_t pipeline_slot, uint64_t run_epoch);
    int stream_sync_timeout_ms() const { return timeout_config_.stream_sync_timeout_ms; }
    int peer_cancel_wait_timeout_ms() const { return stream_sync_timeout_ms(); }

    /**
     * The boundary completion this run's own drain or poll observed, or
     * `Pending` when none did.
     *
     * Retained from the observation rather than re-derived: by the time a
     * caller asks, the drain's cleanup has retired the fence's arming, so the
     * fence can no longer answer for this run. Reads no device state.
     */
    RunCompletionFence::Completion observed_run_boundaries(const NativeRunIdentity &identity) const;

    /**
     * Consume every notification reported since this runner last looked, and
     * return how many named a stream **this runner's runs submit on**.
     *
     * A notice that matches refuses this runner's *future* admission, through
     * the suspicion `accepts_new_run` reads. It decides no run: the notice names
     * a device and a stream, carries no run identity, and can arrive late (16 s
     * is the longest lag measured, not a bound), so it can name a fault from an
     * earlier run than the one being finalized. It starts no drain, reset or
     * recovery either, and reclaims nothing.
     *
     * The match is membership, not provenance. It says a fault landed on a
     * stream this runner's runs use — on a5 that stream also carries binary
     * load, AICPU init and callable registration — not that a run caused it and
     * not that a run was impaired. So a control-plane failure the host already
     * reported synchronously can still refuse later admission.
     *
     * Attribution is per stream, not merely per device: the notice's `device_id`
     * is logical (the same space this runner names its device in) and its
     * `stream_id` is a driver id compared against the ids this device's runs
     * were recorded on at launch. A notice matching none of them is unattributed
     * while that history is complete, and *undecided* once an id is missing —
     * evicted by capacity, or never obtained because the query failed. Neither
     * refuses anything, and neither does a lost or dropped notice; the ring is
     * process-wide, and this runner speaks for its own streams.
     */
    uint64_t consume_device_fault_notices() noexcept;

    /** Evidence this device's fault channel has produced in the live generation. */
    const DeviceHealthState &device_health() const { return device_health_; }

    /**
     * Per-slot task-timing dispatch/finish (ns) on the same device-clock timeline
     * as the phases. Both 0 for an untagged or incomplete slot. `slot` is 0..15
     * — a *task* timing slot, unrelated to `pipeline_slot`.
     */
    uint64_t last_task_slot_dispatch_ns(uint32_t pipeline_slot, int slot) const {
        return device_run_timing(pipeline_slot).task_slot_dispatch_ns[slot];
    }
    uint64_t last_task_slot_finish_ns(uint32_t pipeline_slot, int slot) const {
        return device_run_timing(pipeline_slot).task_slot_finish_ns[slot];
    }

    /**
     * Upload an entire ChipCallable buffer to device memory in one shot.
     * Walks child_offsets_ to compute total byte size, allocates device
     * GM once, fixes up each child's resolved_addr_ in an internal host
     * scratch (= device-side address of that child's binary code),
     * H2D's once, and returns the device-side address of the
     * ChipCallable header.
     *
     * Pool-managed: identical buffer bytes (FNV-1a 64-bit content hash)
     * hit the dedup cache and return the cached chip_dev without
     * reallocating. Each successful upload retains one reference; ownership is
     * transferred into a CallableState or released on registration failure.
     *
     * Callers compute child addresses as
     *     chip_dev + offsetof(ChipCallable, storage_) + child_offset(i)
     * for their own validation. The same arithmetic also builds the callable's
     * function tables here, in the aligned tail of this one allocation, so a run
     * binds a reference to them instead of rebuilding them.
     *
     * @param callable  Host-side ChipCallable pointer.
     * @return Device GM address of the ChipCallable header, or 0 on failure.
     */
    uint64_t upload_chip_callable_buffer(const ChipCallable *callable);
    int release_chip_callable_buffer(uint64_t hash);

    /**
     * Stage a per-callable_id orchestration SO from the retained ChipCallable and
     * remember the supporting metadata (entry/config symbol names). The
     * orchestration SO is the leading slice of ChipCallable::storage_ inside the
     * retained chip buffer, whose hash is also how a bind reaches that
     * callable's function tables.
     *
     * @param callable_id   Caller-stable id, must be in [0, MAX_REGISTERED_CALLABLE_IDS).
     * @param chip_buffer_hash  FNV-1a hash of the retained ChipCallable buffer.
     * @param chip_dev      Device GM address of the retained ChipCallable header.
     * @param orch_so_data  Host pointer to orchestration SO bytes (owned by caller).
     * @param orch_so_size  Size of orchestration SO in bytes.
     * @param func_name     Entry symbol name (copied).
     * @param config_name   Config symbol name (copied).
     * @return 0 on success, negative on failure.
     */
    int record_device_orch_callable(
        int32_t callable_id, uint64_t chip_buffer_hash, uint64_t aicore_image_hash, uint64_t chip_dev,
        const void *orch_so_data, size_t orch_so_size, const char *func_name, const char *config_name,
        std::vector<ArgDirection> signature
    );

    /**
     * Host-orchestration variant of record_device_orch_callable: stores a dlopen
     * handle + entry-symbol pointer that runtime_maker resolved on the
     * host (host_build_graph variant). Mutually exclusive with the
     * trb-shaped overload — exactly one is invoked for a given
     * callable_id, picked by the C ABI based on which staging fields
     * the runtime carries after register_callable_impl. dlopen handle
     * is owned by `DeviceRunnerBase` from this call onward and
     * dlclose'd by `unregister_callable`. Increments `host_dlopen_total_`.
     */
    int record_host_orch_callable(
        int32_t callable_id, uint64_t chip_buffer_hash, uint64_t aicore_image_hash, void *host_dlopen_handle,
        void *host_orch_func_ptr, std::vector<ArgDirection> signature, bool calendar_pgo_disabled
    );

    /**
     * Drop the registered state for `callable_id`. Decrements the retained
     * chip buffer's hash-keyed refcount and frees when it hits zero. hbg path
     * also dlcloses the host dlopen handle.
     *
     * @return 0 on success or if the id was not registered.
     */
    int unregister_callable(int32_t callable_id);
    std::shared_ptr<void>
    acquire_callable_host_state(int32_t callable_id, CallableHostStateKind kind, HostCallableStateFactory factory);
    void disable_calendar_pgo() { calendar_pgo_disabled_ = true; }

    /**
     * True iff `callable_id` has registered state staged via
     * `record_device_orch_callable*`. Lets the c_api layer reject `simpler_run`
     * calls without a matching `simpler_register_callable`.
     */
    bool has_callable(int32_t callable_id) const;

    /**
     * Serializes the registration, unregistration and finalize entry points,
     * so an auto-ID scan and the ID it claims are one atomic step with respect
     * to explicit-ID registration and unregistration. Runs, initialization and
     * destroy are still caller-serialized.
     */
    std::mutex &callable_registration_mutex() { return callable_registration_mu_; }

    /**
     * Content-derived stable identity for a registered callable: the
     * ELF Build-ID 64-bit hash of its orchestration SO (CallableState::hash,
     * computed at record_device_orch_callable time via elf_build_id_64). Returns 0 when
     * the callable_id is not registered.
     *
     * Stable across slot reuse (unlike callable_id, which is a recyclable
     * slot index) and across processes / runs (same SO bytes → same hash),
     * so DFX trace markers use it as the `hid` grouping key to attribute
     * per-stage timing to a specific callable.
     */
    uint64_t callable_hash(int32_t callable_id) const;

    /**
     * Publish this run's core geometry onto `Runtime` before the graph is
     * built: resolves `block_dim`, derives `num_aicore = block_dim *
     * cores_per_blockdim_`, range-checks against `RUNTIME_MAX_WORKER`,
     * publishes the Runtime's `worker_count` / `aicpu_thread_num`,
     * and zero-initializes the handshake worker array with AIC/AIV core
     * typing (first `block_dim` cores are AIC, remaining are AIV).
     *
     * Callers run this before `bind_callable_to_runtime` so a host-side
     * orchestrator sees the real core count while it submits, rather than
     * the zeros a freshly constructed `Runtime` carries. Needs
     * `ensure_device_initialized()` to have latched `max_block_dim_`.
     *
     * Returns 0 on success, -1 on a bad `block_dim` / `aicpu_thread_num`.
     */
    int prepare_launch_shape(Runtime &runtime, const CallConfig &config);

    /** Latch a prepared Runtime's geometry immediately before execution. */
    void activate_launch_shape(const Runtime &runtime);

    // Pure preflight: capture cannot replay Host orchestration writes.
    int validate_caller_submission_args(int32_t callable_id, const void *args) const;

    /**
     * Point a fresh Runtime at a previously-registered callable and complete
     * the per-run binding in one step. Installs the reference to that
     * callable's registration-owned function tables and its
     * active_callable_id, then calls the runtime's bind_callable_to_runtime_impl
     * with the CallableState-derived host_orch_func_ptr + signature (kept
     * internal to the runner rather than returned across the c_api boundary).
     *
     * @param api               Context-bound platform device-memory hooks.
     * @param orch_args         const ChipStorageTaskArgs* for this run (void* to
     *                          keep task_interface headers out of this header).
     * @param ring_task_window  Per-ring overrides (trb); ignored by hbg.
     * @return 0 on success, non-zero on failure (unregistered id, a callable
     *         whose registration block is gone, or the underlying
     *         bind_callable_to_runtime_impl rc).
     */
    int bind_callable_to_runtime(
        Runtime &runtime, int32_t callable_id, const HostApi *api, const void *orch_args,
        const uint64_t *ring_task_window, const uint64_t *ring_heap, const uint64_t *ring_dep_pool
    );

    /**
     * Number of distinct callable_ids the AICPU has been asked to
     * dlopen for. Monotonically increases when an AICPU load succeeds
     * during prepare prewarm or first-run fallback; `unregister_callable`
     * does NOT decrement it. So a `prepare → unregister → re-prepare`
     * sequence reports 2 (each AICPU dlopen counted once), even though one cid is
     * currently registered.
     */
    size_t aicpu_dlopen_count() const { return aicpu_dlopen_total_; }

    /**
     * Number of host-side dlopen() invocations triggered by
     * `record_host_orch_callable`. Mirrors `aicpu_dlopen_count` but
     * counts the host_build_graph variant's host-side dlopens; it
     * never decrements.
     */
    size_t host_dlopen_count() const { return host_dlopen_total_; }

    /**
     * Which device-side scheduler the most recent bind selected, as a
     * SCHEDULER_RUNTIME_MODE_* value, or 0 when no bind has published one.
     *
     * Latched rather than read back from the runtime: the launch descriptor's
     * copy is cleared when a run releases its bindings, so by the time a caller
     * could look it is already 0. Never cleared here — a later bind overwrites
     * it, and `scheduler_mode_publish_count()` is what distinguishes "this bind
     * chose again" from "nothing has changed since the last one".
     */
    uint32_t last_scheduler_runtime_mode() const {
        return last_scheduler_runtime_mode_.load(std::memory_order_relaxed);
    }
    size_t scheduler_mode_publish_count() const {
        return scheduler_mode_publish_total_.load(std::memory_order_relaxed);
    }
    void record_scheduler_runtime_mode(uint32_t mode) {
        last_scheduler_runtime_mode_.store(mode, std::memory_order_relaxed);
        scheduler_mode_publish_total_.fetch_add(1, std::memory_order_relaxed);
    }

    /**
     * Number of run stream generations this runner has created. AICPU streams
     * belong to pipeline slots, while an AICore stream is reused only for the
     * same AICore image. Arches whose runs use the persistent pair report 0.
     */
    virtual size_t run_stream_set_create_count() const { return 0; }

    /**
     * Copy out what this runner's `finalize()` observed about its own device
     * teardown, if it recorded one.
     *
     * A runner that records nothing answers false, which is how a backend
     * outside the recording scope reports "no observation" rather than a
     * teardown that did not happen.
     */
    bool copy_teardown_report(SimplerTeardownReport *out) const { return teardown_recorder_.copy_to(out); }

    /**
     * Device-orchestration callable registration used internally by
     * simpler_register_callable(): launches `simpler_aicpu_register_callable` with a
     * RegisterCallableArgs descriptor so the AICPU dlopens the callable's
     * orch SO. Host-orchestration callables are a no-op. On success, AICPU has
     * populated orch_so_table_[callable_id]; a later run validates that the
     * active callable_id names this registered entry.
     */
    int launch_device_register(int32_t callable_id);

    /**
     * Commit host-side AICPU seen/counting state after a device-side SO load
     * has returned success. Calling this before the device helper succeeds can
     * make a later run advertise a false cache hit.
     */
    int commit_device_register(int32_t callable_id);

    // ---- Virtual entry points called by the shared c_api ----------------
    //
    // The shared `runtime_c_api` glue (`src/common/platform/onboard/host/
    // c_api_shared.cpp`) works through `DeviceRunnerBase *` and dispatches
    // through these virtuals. Each arch's `DeviceRunner` overrides the
    // enqueue/poll/drain lifecycle and `finalize`; a2a3 and a5 both override
    // `set_dep_gen_enabled` (an arch without dep_gen keeps the base no-op
    // default).

    /**
     * Whether this runner may start another run without first being finalized.
     * The shared c_api checks this at every run boundary (prepare / launch /
     * finalize), so a poisoned runner fails admission ahead of the arch-specific
     * enqueue fail-fast guard.
     */
    virtual bool can_accept_run() const = 0;

    const std::shared_ptr<UrmaCommContext> &urma_comm_context() const { return urma_comm_; }

    /**
     * Whether the shared c_api may admit a new run on this runner.
     *
     * Composes the arch's own quarantine with the device-fault channel's
     * generation-scoped suspicion; `device_admits_new_run` states what each
     * refusal means and how each clears. Admission sites ask this. The two
     * diagnostic readers of `can_accept_run()` — the clock-correlation session's
     * abandon flag — deliberately keep asking the arch flag alone, because a
     * matched notice says nothing about whether this run's own DFX resources are
     * safe to release normally.
     */
    bool accepts_new_run() const { return device_admits_new_run(!can_accept_run(), device_health_); }

    /**
     * Stop admission when submitted work has no completion proof. This path
     * needs no current device/context and performs no RTS operation. The arch
     * flag is set before fallible host bookkeeping; only owner recovery may
     * retire it. The default is for runners with no device state.
     */
    virtual void mark_device_unusable(int /*runtime_rc*/) {}

    /**
     * An AICore launch or stream sync failed outside the per-run path. The arch
     * runner drains what it can and flips its device-unusable flag, so the next
     * admission fails fast and finalize() takes its fatal teardown path instead of
     * per-resource release on a faulted card. The base default is a no-op for
     * runners that track no such state.
     */
    virtual void recover_device_or_mark_unusable(int /*aicore_rc*/) {}

    /** Invalidate retained run streams after new AICore code is published. */
    virtual void mark_run_streams_stale() {}

    /**
     * Whether this runner can order one run's submission behind another's right
     * now.
     *
     * Base answer: no. The ordering edge is queued onto per-run streams, so a
     * backend with no such pair has nothing to queue it into, and one whose
     * AICore stream is awaiting replacement cannot both keep a live run on it
     * and give a joining run a stream free of the previous code image.
     */
    virtual bool ready_to_join_launch() const { return false; }

    /** Provision/abandon platform resources owned by one prepared native run. */
    virtual int provision_native_run_resources(uint32_t /*pipeline_slot*/) { return 0; }
    virtual int abandon_native_run_resources(uint32_t /*pipeline_slot*/) { return 0; }

    struct RunStreams {
        rtStream_t aicpu{nullptr};
        rtStream_t aicore{nullptr};
        bool ready() const { return aicpu != nullptr && aicore != nullptr; }
    };

    struct PreparedExecution {
        PreparedExecution(
            const NativeRunIdentity &identity_in, Runtime &runtime_in, const CallConfig &config_in,
            uint32_t pipeline_slot_in
        ) :
            identity(identity_in),
            runtime(&runtime_in),
            config(config_in),
            dfx(DfxRunConfig::from(config_in)),
            scope_stats_capacity(runtime_in.scope_stats_capacity()),
            pipeline_slot(pipeline_slot_in) {
            // Device publication and host export share one resolved selection.
            runtime_in.dev.pmu_event_type = dfx.pmu_enabled ? static_cast<uint32_t>(dfx.pmu_event_type) : 0;
        }
        PreparedExecution(const PreparedExecution &) = delete;
        PreparedExecution &operator=(const PreparedExecution &) = delete;
        PreparedExecution(PreparedExecution &&other) noexcept :
            identity(other.identity),
            runtime(std::exchange(other.runtime, nullptr)),
            config(other.config),
            dfx(std::move(other.dfx)),
            scope_stats_capacity(other.scope_stats_capacity),
            pipeline_slot(other.pipeline_slot),
            num_aicore(other.num_aicore),
            launch_aicpu_num(other.launch_aicpu_num),
            kernel_args(std::move(other.kernel_args)),
            prepared_resources(std::move(other.prepared_resources)),
            urma_report_source(std::exchange(other.urma_report_source, 0)),
            urma_report_target(std::exchange(other.urma_report_target, nullptr)),
            streams(std::exchange(other.streams, RunStreams{})),
            stream_owner(std::exchange(other.stream_owner, nullptr)),
            stream_lifetime(std::move(other.stream_lifetime)),
            artifact_identity(other.artifact_identity),
            caller_stream(std::exchange(other.caller_stream, nullptr)),
            caller_owns_submission(other.caller_owns_submission),
            diagnostic_window_open(std::exchange(other.diagnostic_window_open, false)),
            caller_dfx_open(std::exchange(other.caller_dfx_open, 0)),
            caller_dfx_error(other.caller_dfx_error),
            caller_chip_end_rejected(other.caller_chip_end_rejected),
            dfx_execution_sealed(other.dfx_execution_sealed),
            dfx_execution_ends(std::move(other.dfx_execution_ends)),
            closing_backing(std::move(other.closing_backing)),
            closing_callable(std::move(other.closing_callable)),
            resources_owned(std::exchange(other.resources_owned, false)),
            aicore_retirement_attempted(std::exchange(other.aicore_retirement_attempted, false)),
            joinable_boundary(other.joinable_boundary),
            join(other.join),
            physical_complete(other.physical_complete),
            retirement_diagnostics_rc(other.retirement_diagnostics_rc),
            retirement_device_rc(other.retirement_device_rc),
            scheduler_runtime_mode(other.scheduler_runtime_mode),
            aicpu_fault_watch(std::exchange(other.aicpu_fault_watch, false)),
            aicpu_fault_sdk_rc(other.aicpu_fault_sdk_rc) {}
        PreparedExecution &operator=(PreparedExecution &&) = delete;

        NativeRunIdentity identity{};
        Runtime *runtime{nullptr};
        CallConfig config{};
        /**
         * This run's diagnostics configuration, resolved from its own config.
         *
         * Every phase of the run reads its DFX configuration from here rather
         * than from the runner's members: prepare because it can overlap a
         * predecessor whose configuration is still the one bound on the runner,
         * and launch/drain so that one run answers for its whole lifetime from a
         * single value. A run that degrades a channel (a5 disables PMU when its
         * init fails) writes that here, where it reaches this run's arming and
         * teardown and no other run's.
         */
        DfxRunConfig dfx{};
        simpler::dfx::scope_stats_runs::CapacityMetadata scope_stats_capacity;
        uint32_t pipeline_slot{UINT32_MAX};
        int num_aicore{0};
        int launch_aicpu_num{0};
        KernelArgsHelper kernel_args{};
        std::shared_ptr<const PreparedRunResources> prepared_resources;
        uint64_t urma_report_source{0};
        void *urma_report_target{nullptr};
        // Bound before publication under the execution claim, unchanged through
        // retirement. The runner retains its Core stream and the caller owns
        // an aliased CPU stream. Neither preparation nor moving this state
        // transfers ownership of the streams themselves.
        RunStreams streams{};
        // The runner owns this pair until teardown; the call's lifetime lease
        // retains its actual handles. An exclusive pool also excludes reuse
        // while the call still holds that lease.
        RunStreamPair *stream_owner{nullptr};
        std::shared_ptr<void> stream_lifetime;
        /**
         * This run's whole published identity, copied from its descriptor.
         *
         * `identity` above is what later phase calls address the run by and has
         * no field for `run_id`; a diagnostic artifact needs that plus the
         * submitting Worker's provenance to be attributed to its submission. An
         * all-zero `owner_instance_id` means the caller stated none.
         */
        NativeRunArtifactIdentity artifact_identity{};
        rtStream_t caller_stream{nullptr};
        bool caller_owns_submission{false};
        bool diagnostic_window_open{false};
        uint32_t caller_dfx_open{0};
        int caller_dfx_error{0};
        bool caller_chip_end_rejected{false};
        bool dfx_execution_sealed{false};
        std::vector<DfxExecutionEndRecord> dfx_execution_ends;
        std::vector<WorkspaceManager::BackingIdentity> closing_backing;
        std::shared_ptr<const PreparedRunResources::CallableUse> closing_callable;
        bool resources_owned{false};
        bool aicore_retirement_attempted{false};
        /**
         * Whether this run constructs a whole-operator completion boundary: an
         * intra-run wait for its own AICore boundary queued ahead of its AICPU
         * boundary record, so that the AICPU boundary covers both kernels.
         *
         * A property of the launching Worker's configured depth rather than of
         * this run, because a predecessor is launched before any successor can
         * be authorized to join it — a boundary constructed only once a join is
         * known would never exist when it is needed. At depth one it stays
         * false and the launch path is the one that shipped without it.
         */
        bool joinable_boundary{false};
        /**
         * The predecessor this run was ordered behind, or an empty join for an
         * ordinary launch. Set at launch, not at prepare: a prepared successor
         * whose predecessor retires first launches ordinarily, and a join
         * decided at prepare would by then name a run that is gone.
         */
        NativeRunJoin join{};
        bool physical_complete{false};
        int retirement_diagnostics_rc{0};
        // Sticky device failure discovered during retirement, after the run
        // boundary completed. Later poll/wait calls must preserve this result.
        int retirement_device_rc{0};
        uint32_t scheduler_runtime_mode{0};
        bool aicpu_fault_watch{false};
        int aicpu_fault_sdk_rc{0};
    };

    virtual int prepare_collector_storage(const Runtime &, PreparedExecution &) { return PTO_RUNTIME_ERR_UNSUPPORTED; }

    // Reads host-owned run/registration state before device recovery or cleanup.
    void log_run_failure(const PreparedExecution &prepared, int rc) const;

    struct ActiveExecution {
        explicit ActiveExecution(std::unique_ptr<PreparedExecution> prepared_in, LaunchProgress progress_in) noexcept :
            prepared(std::move(prepared_in)),
            progress(progress_in) {}
        ActiveExecution(const ActiveExecution &) = delete;
        ActiveExecution &operator=(const ActiveExecution &) = delete;
        ActiveExecution(ActiveExecution &&) noexcept = default;
        ActiveExecution &operator=(ActiveExecution &&) noexcept = default;

        std::unique_ptr<PreparedExecution> prepared;
        LaunchProgress progress{LaunchProgress::NotStarted};
        RunStreamPair::RetirementReceipt stream_retirement;
    };

    bool observes_shared_program_streams(const PreparedExecution &run) const {
        return !execution_mode_latch().is_kernel() && !run.caller_owns_submission && run.caller_stream == nullptr &&
               run.streams.ready() && run.streams.aicpu == stream_aicpu_ && run.streams.aicore == stream_aicore_;
    }

    /**
     * Whether `succ` may be ordered behind `pred` while both collect swimlane
     * diagnostics.
     *
     * Read-only in the strongest sense this class can offer: it arms nothing,
     * latches no shape, starts no thread, reserves no bucket and issues no
     * device call. It is asked before `arm_collectors_for_run`, which is the
     * first thing that could rebuild a collector, so a stale shape here is a
     * decline rather than a rebuild under a predecessor that is still
     * producing.
     *
     * A true answer is not a reservation. The bucket it saw free is claimed
     * later by `run_begin`, which rechecks capacity and fatality under the
     * collector's own mutex; between the two only the lane can claim, and the
     * lane is the single thread asking.
     *
     * Both arguments are the configuration owners for their runs: the
     * successor's own prepared execution, and the predecessor's active
     * execution's prepared state. Neither this runner's resident DFX members
     * nor either run's original `CallConfig` substitutes, because a resident
     * member describes whichever run armed last and a `CallConfig` has not been
     * through the per-run degradation a channel may have applied.
     */
    bool can_join_diagnostic_run(const PreparedExecution &succ, const PreparedExecution &pred) const;

    /**
     * This context's diagnostic credit progress, for a blocked admission.
     *
     * `credit_generation()` is non-blocking and safe under a caller's own
     * lane mutex. `wait_for_credit` must not be: the threads that advance the
     * generation are the collectors' writers, and a waiter holding a lane or
     * collector lock could stop the very release it waits for.
     * `cancel_credit_waits` is non-blocking and proves nothing about a waiter
     * having left.
     */
    uint64_t credit_generation() const { return credit_signal_.generation(); }
    int wait_for_credit(uint64_t seen, int32_t timeout_ms) {
        return static_cast<int>(credit_signal_.wait_for(seen, timeout_ms));
    }
    void cancel_credit_waits() { credit_signal_.cancel(); }

    /** Record that a diagnostic output slot or terminal bank came back. */
    void note_diagnostic_credit_released() { credit_signal_.advance(); }

    /**
     * Whether every owner this run enabled could admit it, all or nothing.
     *
     * Each owner contributes three terms: that it can tell two open runs apart
     * at all — which is the presence of a mapped terminal bank, not a count of
     * free ones — that it has a retained admission free, and that it has a bank
     * this run could publish into. A single owner short declines the whole
     * pair, because a run admitted to some owners and not others would publish
     * a partial diagnostic nothing names as partial.
     */
    bool every_enabled_owner_can_admit(const DfxRunConfig &dfx, uint64_t run_epoch, const char **declined_by) const;

    /**
     * The pair decision, with the term that declined.
     *
     * `*declined_by` is a literal naming that term, so a caller can say which
     * one rather than only that something did; it is left untouched when the
     * pair is joinable.
     */
    bool classify_joined_diagnostic_run(
        const PreparedExecution &succ, const PreparedExecution &pred, const char **declined_by
    ) const;

    // The successor a decline was last reported for, so the reason is logged
    // once per run rather than once per scheduling round it waits through.
    mutable std::atomic<uint64_t> joined_decline_logged_epoch_{0};
    // The same, for the successor this layer last agreed to join.
    mutable std::atomic<uint64_t> joined_agreed_logged_epoch_{0};

    /**
     * Fill this run's four queue-pair terminal bank addresses into its kernel
     * arguments, from the banks its own admission reserved.
     *
     * Called once every owner has admitted the run and before anything is
     * submitted: the reservation is made at admission, and the address is what
     * the device needs before its producers start. Every field is written on
     * every run, including the ones that resolved nothing, so a successor
     * cannot inherit a predecessor's address from reused argument storage.
     *
     * A zero field is a complete answer — the owner is off, its retention is
     * off, or it holds no bank — and the device publishes no accounting for it
     * rather than deriving an address.
     */
    void resolve_run_terminal_banks(const DfxRunConfig &dfx, uint64_t run_epoch, KernelArgsHelper &kernel_args) const;

    /**
     * Initialize each enabled retained owner's terminal array, once per collector.
     *
     * Already-open owners and owners with retention disabled are skipped. A
     * required array that cannot be initialized returns an error before launch;
     * live counters cannot substitute for its per-run accounting.
     */
    int open_run_terminal_banks_for_enabled_owners(const DfxRunConfig &dfx);

    /** Wire every collector's capacity release to this context's signal. */
    void install_credit_release_notifiers();

    /**
     * Whether any collector still holds retained data a writer has not
     * published.
     *
     * Asked before a stale-shape rebuild, which frees the pools those writers
     * are reading. The joined gate already declines a pair whose shape would
     * rebuild, but an ordinary front run takes the same rebuild and is not
     * covered by that gate — and a retained predecessor's writer outlives its
     * run's native retirement by design, so "no run is executing" is not the
     * same question as "no writer is reading".
     */
    bool retained_consumers_outstanding() const;

    /** The dep_gen half, on the arch runner that owns that collector. */
    virtual bool dep_gen_retained_runs_outstanding() const { return false; }

    /** The dep_gen half, on the arch runner that owns that collector. */
    virtual void install_dep_gen_credit_release_notifier(const std::function<void()> & /*notify*/) {}

    /** The dep_gen half, on the arch runner that owns that collector. */
    virtual int open_dep_gen_run_terminal_banks(const DfxRunConfig & /*dfx*/) { return 0; }

    struct LaunchOutcome {
        int rc{-1};
        LaunchProgress progress{LaunchProgress::NotStarted};
        std::unique_ptr<PreparedExecution> prepared{};
        std::unique_ptr<ActiveExecution> active{};
        LaunchReceipt receipt{};

        bool poisoned() const { return progress == LaunchProgress::Partial; }
    };
    virtual int prepare_execution_streams(PreparedExecution &prepared, std::shared_ptr<const void> *lease) {
        *lease = {};
        prepared.streams =
            execution_mode_latch().is_kernel() ? borrowed_run_streams() : RunStreams{stream_aicpu_, stream_aicore_};
        return prepared.streams.ready() ? 0 : PTO_RUNTIME_ERR_INVALID_STATE;
    }
    virtual int reclaim_execution_streams() { return 0; }
    int prepare_run_storage(uint32_t pipeline_slot);
    int retain_prepared_run_resources(PreparedExecution &prepared, RegionBanks banks, int32_t callable_id = -1);
    int retain_prepared_run_resources(PreparedExecution &prepared, uint32_t arena_bank, int32_t callable_id = -1) {
        return retain_prepared_run_resources(prepared, RegionBanks{arena_bank, arena_bank, arena_bank}, callable_id);
    }
    int prepare_caller_diagnostics(PreparedExecution &prepared);
    int reclaim_caller_backing(PreparedExecution &prepared);
    int close_caller_diagnostics(PreparedExecution &prepared);
    int prepare_caller_submission(void *owner, PreparedExecution &prepared);
    void yield_caller_submission(void *owner, const NativeRunIdentity &identity);
    int finish_caller_submission(ActiveExecution &active);
    void release_caller_submission(void *owner) { caller_device_buffers_.release_reference(owner, false); }
    bool caller_diagnostics_supported(const PreparedExecution &prepared) const;
    virtual bool supports_caller_scope_stats() const { return false; }
    virtual bool supports_caller_pmu() const { return false; }
    virtual bool supports_caller_swimlane() const { return false; }
    virtual bool supports_caller_args_dump() const { return false; }
    bool prepared_storage_in_use() const;
    bool prepared_resources_can_abandon() const;

    /**
     * Prepare host-owned execution state without crossing the device launch
     * boundary. The returned object owns everything needed by launch.
     */
    virtual int prepare_execution(
        Runtime &runtime, const CallConfig &config, uint32_t pipeline_slot, const NativeRunIdentity &identity,
        std::unique_ptr<PreparedExecution> *prepared
    ) = 0;
    /**
     * Allocate the active owner before entering the backend. An escaping backend
     * exception returns Partial with that same prepared state still owned; only
     * an explicit NotStarted result returns it for rollback.
     */
    LaunchOutcome launch_execution(std::unique_ptr<PreparedExecution> prepared, LaunchPermit permit) noexcept;
    virtual void abandon_prepared_execution(PreparedExecution &prepared) noexcept = 0;

    /**
     * Query the active run without waiting. Returns one of the
     * SIMPLER_NATIVE_RUN_POLL_* values.
     */
    virtual int poll_execution(const ActiveExecution &active) = 0;
    // Releases execution resources only after a nonblocking last-use proof.
    // The live call retains its original streams and result storage for wait.
    virtual int retire_completed_execution(ActiveExecution &active) { return poll_execution(active); }
    // Called only after wait_execution_proofs succeeds.
    virtual int retire_execution_after_wait(ActiveExecution &active) { return retire_completed_execution(active); }
    // Prove the own boundaries and named waits. The native run context owns
    // the subsequent execution and workspace retirement as one sequence.
    virtual int wait_execution_proofs(ActiveExecution &active);
    virtual std::optional<int> progress_execution_proofs(ActiveExecution &active);

    /**
     * Observe the actual streams, publish any remaining DFX, and retire proved
     * execution resources. Semantic observation is separate from physical poll.
     *
     * Returns the device result and this run's diagnostics result separately;
     * see `DrainOutcome` for which of them a caller owes each of its own
     * obligations to.
     */
    virtual DrainOutcome drain_execution(ActiveExecution &active) = 0;

    /**
     * Validate the execution environment before architecture-specific cleanup.
     * The public entry is non-virtual; subclasses implement finalize_impl().
     */
    int finalize();
    bool terminal_reset_confirmed() const {
        return terminal_close_generation_.has_value() && device_health_.generation() != *terminal_close_generation_;
    }
    void abandon_native_run_owners_after_reset();

    /**
     * Fill the `InitArgs` fields only one architecture defines, before the init
     * entry uploads them. Default: nothing, which is what an architecture whose
     * `InitArgs` carries no such field needs — the base fills the common ones.
     */
    virtual void fill_init_arch_fields(InitArgs & /*init_args*/) {}

    // L0 has a device-wide sampler and per-run GM backing on A5 TMR.
    virtual int validate_l0_ring_size(uint32_t /*requested_mib*/) const { return 0; }
    virtual bool l0_can_admit_joined_run() const { return false; }
    virtual bool withdraw_l0_run(uint64_t /*run_epoch*/) noexcept { return true; }
    virtual bool flush_l0_runs(int /*timeout_ms*/, std::string * /*error*/) { return true; }

    /**
     * Cross-run retention for the DepGen collector, which lives on the arch
     * `DeviceRunner` rather than on this base.
     *
     * The base owns the latch, the flush and the teardown, so it reaches that
     * collector through these. Defaults are no-ops, so a runner without a
     * DepGen collector inherits today's behaviour and a runtime that captures
     * its graph on the host is unaffected.
     */
    virtual void configure_dep_gen_retention(bool /*enabled*/, std::size_t /*budget_bytes*/) {}
    virtual bool dep_gen_retains_runs() const { return false; }
    /**
     * Admit this run before anything is submitted. Non-zero fails the launch.
     *
     * A refusal here has to give back what the other collectors already
     * admitted, or their export slots stay occupied by a run that never
     * reaches a boundary.
     */
    virtual int admit_dep_gen_run(
        const DfxRunConfig & /*dfx*/, uint64_t /*run_epoch*/, simpler::dfx::runs::AdmissionRefusal * /*why*/ = nullptr
    ) {
        return 0;
    }
    /**
     * Whether this run could be admitted to dep_gen's joined path right now.
     *
     * The dep_gen collector lives on the arch runner, so its half of the
     * all-or-nothing admission is asked through here. False where the runtime
     * has no device producer at all, which is also the default for a runner
     * that owns no dep_gen collector.
     */
    virtual bool dep_gen_can_admit_joined_run(uint64_t /*run_epoch*/) const { return false; }
    /** Resolve this run's dep_gen terminal bank, 0 when it holds none. */
    virtual uint64_t dep_gen_run_terminal_bank(uint64_t /*run_epoch*/) const { return 0; }
    /** Release an admitted run whose launch submitted nothing. */
    virtual void withdraw_dep_gen_run(uint64_t /*run_epoch*/) noexcept {}
    virtual bool dep_gen_flush_retained(int /*timeout_ms*/, std::string * /*error*/) { return true; }
    virtual void dep_gen_finish_retained() {}

    /**
     * Hand this thread's finished host-built dependency graph to the exporter.
     *
     * Called from `prepare`, on the thread that ran the orchestration, at the
     * point that thread used to serialize and write the file. With retention
     * off, or for a runtime that captures its graph on the device, this is inert
     * and the caller writes synchronously as before.
     *
     * Reports whether a graph that should have been published was. A failure is
     * sticky until a flush reports it and never changes the run's result.
     */
    bool seal_host_dep_gen_graph(const DfxRunConfig &dfx) noexcept;
    bool host_graph_retains_runs() const { return host_graph_exporter_.retains_runs(); }

    /**
     * Launch an AICPU entry with an arbitrary launch-arg payload.
     *
     * Every AICPU launch goes through here: the run entry, whose payload is
     * `KernelArgs` alone or that header followed by this run's entry values,
     * and the non-exec entries whose payload is neither — `simpler_aicpu_init`
     * (InitArgs) and `simpler_aicpu_register_callable` (RegisterCallableArgs).
     * `args_size` is what reaches `rtsLaunchCpuKernel` as `argsSize`, so it is
     * how far past the header RTS copies.
     *
     * @param stream       AICPU stream
     * @param args         Payload pointer (host memory; CANN copies it in)
     * @param args_size    Payload size in bytes
     * @param kernel_name  Name of the kernel to launch
     * @param aicpu_num    Number of AICPU instances to launch
     * @return 0 on success, error code on failure
     */
    int launch_aicpu_payload(rtStream_t stream, void *args, size_t args_size, const char *kernel_name, int aicpu_num);

    /**
     * Launch an AICore kernel using the binary registered during preparation.
     * Direct launch users also ensure registration before submission. All calls
     * reuse the cached `aicore_bin_handle_`. CANN has no public
     * `rtUnregisterAllKernel`, so re-registering on every run would pin
     * another device-side copy of the ELF and quickly exhaust HBM —
     * manifested in CI as 207001 at `rtKernelLaunchWithHandleV2` with a
     * 507899 cascade at `rtStreamCreate`.
     *
     * `k_args` is projected into `AicoreLaunchArgs` and reaches the AICore
     * kernel as the `rtArgsEx_t` parameter block itself — by value, with no
     * device-resident copy. The projection carries this run's final values, so
     * the call must follow collector arming.
     */
    int launch_aicore_kernel(rtStream_t stream, const KernelArgsHelper &helper);
    int ensure_aicore_binary_registered();

    /**
     * Walk the SDMA control path once per channel, so the first TPREFETCH_ASYNC
     * of a run does not pay it. Called from ensure_dma_workspace_warmed() once
     * the workspace is live, on `stream_aicore_`, and synchronized before
     * returning.
     *
     * `binary` is a vector-only ELF, registered separately from the executor
     * (`RT_DEV_BINARY_MAGIC_ELF_AIVEC`, its own handle) because the executor is a
     * resident loop launched per run with a `block_dim_` that is still 0 here.
     *
     * Unavailability is best-effort and returns 0: an absent binary, no channels,
     * a failed registration or allocation, and a channel that declines to warm all
     * cost only first-call latency. A failed launch or stream sync is not, because
     * it means an AICore operation faulted on this card; that marks the runner
     * unusable and returns the error so the caller does not hand a poisoned device
     * to the first run.
     *
     * @return 0 when the warmup ran or was unavailable, the device error otherwise.
     */
    int launch_sdma_warmup_kernel(const void *binary, size_t size);

    /**
     * Read back the warmup kernel's per-channel status slots and report how many
     * channels came up warm, splitting the remainder into channels that declined
     * the warmup's preconditions and channels no core reached. Takes ownership of
     * `status_dev` and frees it. `elapsed_ms` is the launch-to-sync wall time,
     * reported alongside the count because it is the init-time cost being traded
     * for first-run latency.
     */
    void report_sdma_warmup_status(void *status_dev, uint32_t channel_count, double elapsed_ms);

    /**
     * Enablement setters for the four shared diagnostics sub-features.
     * Applied from the per-run CallConfig by `apply_call_config()` before
     * prepare. Execution paths do not read these: a run's own diagnostics
     * configuration reaches them on its `PreparedExecution::dfx`, and the runner
     * keeps only what a device-context query answers from.
     *
     * `set_dep_gen_enabled` is a2a3-only and lives on the subclass.
     */
    void set_chip_swimlane_enabled(int level) { chip_swimlane_level_ = static_cast<ChipSwimlaneLevel>(level); }
    uint32_t chip_swimlane_level() const { return static_cast<uint32_t>(chip_swimlane_level_); }
    void set_pmu_enabled(bool enabled) { pmu_enabled_ = enabled; }
    /**
     * The runner's currently applied PMU selection.
     *
     * This is the fallback for HostApi callers without a native run. A prepared
     * successor sizes its storage from its own HostApi diagnostic snapshot,
     * while the runner can still hold the active predecessor's selection.
     */
    bool pmu_enabled() const { return pmu_enabled_; }
    /**
     * One run's host-side JSON section, addressed by that run's epoch.
     *
     * The epoch is the caller's, not this runner's: a runner serves every run
     * it is given, and a retained predecessor publishes after its successor has
     * been admitted, so nothing here knows whose section this is.
     */
    bool publish_chip_swimlane_extension(
        uint64_t run_epoch, ChipSwimlaneExtensionSection section, const char *json_value, size_t json_size
    ) {
        // Handed on as the caller's bytes: the collector copies them once,
        // inside the charge its per-run budget admitted, so no payload-sized
        // temporary is materialized on a path that may refuse it.
        return chip_swimlane_collector_.set_json_extension(run_epoch, section, json_value, json_size);
    }
    /**
     * Hand one pipeline slot's host-phase state to the run about to bind into
     * it, from that run's own config. Called before every bind, because the
     * runner's members describe whichever run last held the execution claim.
     */
    void begin_host_phase_run(uint32_t pipeline_slot, const DfxRunConfig &dfx);
    HostPhaseRecordPool *host_phase_pool_arm(uint32_t pipeline_slot, bool producer_wants_records) noexcept;
    void host_phase_pool_finish(uint32_t pipeline_slot, uint64_t submitted_tasks, uint64_t invocation_id) noexcept {
        if (pipeline_slot >= host_phase_runs_.size()) return;
        host_phase_runs_[pipeline_slot].records.finish(submitted_tasks, invocation_id);
    }
    /** Hand this pass's records to the swimlane reader, just before its export. */
    bool host_clock_alignment_log_required(uint32_t pipeline_slot) const {
        return pipeline_slot < host_phase_runs_.size() && host_phase_runs_[pipeline_slot].needs_clock_alignment();
    }
    void publish_host_phase_records_to_swimlane(uint32_t pipeline_slot, uint64_t chip_recording_key);
    /**
     * Hand this run's host-phase state to the resident collector, under the
     * execution claim — the first point at which writing the collector cannot
     * land on a predecessor's. `set_host_orchestrated` rides along because the
     * collector's initialize() reads it when it sizes the orch phase pool, and
     * that now runs from the same launch arming.
     */
    void publish_host_phase_run_to_collector(uint32_t pipeline_slot) noexcept;
    /**
     * This slot's own host-orchestration state, for a run that must not read
     * the collector's single resident copy.
     */
    bool host_orchestrated_for_slot(uint32_t pipeline_slot) const noexcept {
        if (pipeline_slot >= host_phase_runs_.size()) return false;
        return host_phase_runs_[pipeline_slot].host_orchestrated;
    }

    /**
     * Write this pass's per-event host phase records under `output_prefix`.
     *
     * Host-only: every phase recorded is produced on the host during bind and the
     * store is finished before launch, so a caller that never reaches the device
     * can still produce the artifact. The store writes a pass at most once, so
     * every path that can end a run may call this unconditionally.
     */
    void write_host_phase_records_artifact(const std::string &output_prefix, uint32_t pipeline_slot);

    /**
     * Latch the part of this run's config a device-context query answers from.
     * The c_api applies it only when no active run can observe the runner-global
     * state. Defined in the .cpp so this header does not need the full CallConfig
     * definition.
     */
    void apply_call_config(const CallConfig &config);

    /**
     * Directory under which all diagnostic artifacts
     * (chip_swimlane_records.json / args_dump/ / pmu.csv) land. Required
     * (non-empty) when any diagnostic is enabled; `CallConfig::validate()`
     * enforces this contract upstream.
     */
    void set_output_prefix(const char *prefix) { output_prefix_ = (prefix != nullptr) ? prefix : ""; }
    const std::string &output_prefix() const { return output_prefix_; }

protected:
    // No value means one physical synchronization still needs progress.
    std::optional<int> advance_execution_proofs(ActiveExecution &active, bool cooperative);

    int poll_stream_pair_execution(const ActiveExecution &active);

    template <typename Diagnose, typename Cleanup>
    int retire_stream_pair_execution(ActiveExecution &active, bool after_wait, Diagnose diagnose, Cleanup cleanup) {
        if (!active.prepared || (after_wait && !active.prepared->physical_complete))
            return after_wait ? static_cast<int>(PTO_RUNTIME_ERR_INVALID_STATE) : SIMPLER_NATIVE_RUN_POLL_ERROR;
        auto &prepared = *active.prepared;
        if (!prepared.resources_owned)
            return prepared.physical_complete ? SIMPLER_NATIVE_RUN_POLL_COMPLETE : SIMPLER_NATIVE_RUN_POLL_ERROR;
        if (!prepared.stream_owner)
            return after_wait ? static_cast<int>(PTO_RUNTIME_ERR_INVALID_STATE) : SIMPLER_NATIVE_RUN_POLL_ERROR;
        if (after_wait) {
            if (!prepared.aicore_retirement_attempted) {
                const int rc = prepared.stream_owner->retire_proven(
                    &prepared, std::chrono::milliseconds(timeout_config_.stream_sync_timeout_ms),
                    active.stream_retirement
                );
                if (rc != 0) {
                    LOG_ERROR(
                        "Could not retire proven stream owner for epoch %llu: %d",
                        static_cast<unsigned long long>(prepared.identity.run_epoch), rc
                    );
                    return rc;
                }
                prepared.aicore_retirement_attempted = true;
            }
            note_prepared_waits_consumed(prepared.identity);
        } else {
            const int poll_rc = poll_stream_pair_execution(active);
            if (poll_rc != SIMPLER_NATIVE_RUN_POLL_COMPLETE) return poll_rc;
            prepared.physical_complete = true;
            const int wait_rc = poll_boundary_waits(prepared);
            if (wait_rc != SIMPLER_NATIVE_RUN_POLL_COMPLETE) return wait_rc;
        }
        // The execution holds its slot and original lease while diagnostics can throw.
        diagnose(prepared);
        if (!prepared.aicore_retirement_attempted) {
            const int rc = prepared.stream_owner->retire(RunStreamPair::CompletionStatus::Complete, &prepared);
            if (rc != 0) return SIMPLER_NATIVE_RUN_POLL_ERROR;
            prepared.aicore_retirement_attempted = true;
        }
        cleanup(prepared);
        return SIMPLER_NATIVE_RUN_POLL_COMPLETE;
    }

    // Architecture-specific bind used by attach_current_thread and teardown.
    virtual int bind_current_thread(int device_id);

    // Context-fixed architecture resources use the real hidden control stream.
    // Per-call thread selection and Program's lazy initialization stay separate.
    virtual int prepare_kernel_arch_context(rtStream_t /*control_stream*/) { return 0; }
    virtual int release_arch_context_resources(bool /*abandon_device_resources*/) { return 0; }
    virtual LaunchTransactionResult launch_execution_impl(PreparedExecution &prepared, LaunchPermit permit) = 0;

    /**
     * Program-mode initialization: attach the calling thread, create persistent
     * streams, query core limits, register the AICPU runtime, provision DMA,
     * complete AICPU initialization, then warm DMA. Resources are reused on
     * subsequent calls. Executor/dispatcher bytes and the DMA request must
     * already be installed on the runner.
     */
    int initialize_program_device();

    /**
     * Kernel-mode validation: require dispatch admission, AICPU registration
     * and completed initialization, then validate this thread's borrowed
     * context. Creates no resources and does not bind a device.
     */
    int validate_kernel_context_ready();

    // Ctor is protected: this class is for inheritance only — direct
    // instantiation (`new DeviceRunnerBase()`) is a compile error. The
    // public virtual dtor above lets the shared c_api delete through a
    // base pointer safely.
    DeviceRunnerBase();

    virtual int finalize_impl() = 0;
    // A failed device bind can still leave a process-level SDK reference.
    virtual int finalize_unbound() { return 0; }
    void begin_fatal_close() {
        if (!terminal_close_generation_.has_value()) terminal_close_generation_ = device_health_.generation();
    }
    void stop_shared_collectors_for_device_failure();
    void abandon_shared_collectors_after_device_reset();

    /**
     * `DeviceArena` callback trampolines bridging from C-style
     * `void *(void *ctx, size_t)` / `void (void *ctx, void *)` to this runner.
     * The `ctx` opaque pointer passed at arena construction time is the runner,
     * not the allocator: a context with a latched workspace budget routes its
     * arena backing through the ledger that owns those blocks, and one without
     * a budget reaches the same allocator calls it always did.
     */
    static void *arena_alloc_trampoline(void *ctx, std::size_t size) {
        return static_cast<DeviceRunnerBase *>(ctx)->acquire_arena_backing(size);
    }
    static void arena_free_trampoline(void *ctx, void *p) {
        static_cast<DeviceRunnerBase *>(ctx)->release_arena_backing(p);
    }

    /**
     * Arena backing acquisition and hand-back for one bank region.
     *
     * Unmanaged: the allocator, as before. Managed: the workspace ledger, which
     * may hand back a block an earlier generation still fits and no consumer
     * references, and which treats the hand-back as dropping this run's
     * reference rather than as permission to free.
     */
    void *acquire_arena_backing(std::size_t size);
    void release_arena_backing(void *p);

    /** The runner and bank one arena setup announces its regions against. */
    struct ArenaRegionAnnounce {
        DeviceRunnerBase *runner;
        RegionBanks banks;
    };

    /**
     * This runner's answers to the questions a growth under pressure asks.
     *
     * Defined in the implementation: it holds only lookups into members this
     * class already owns, and the policy built on them belongs to
     * `RunResourceGrowth`, which is reachable without the device SDK.
     */
    class RunResourceEndpointView;

    /**
     * Record that a bank region has given up the block at `base`.
     *
     * A managed block outlives the arena that was using it, so the arena's own
     * free callback cannot end its ownership — and the same callback serves a
     * stage abort, a superseded backing and a teardown, which mean different
     * things here. This is the transaction telling the ledger which of them
     * happened, so a claim that ends stops holding budget: an aborted staging
     * never became a generation anybody named, and a detached region publishes
     * no address at all. Neither drops a run reference or lifts a quarantine,
     * so the bytes still wait for their last true consumer.
     */
    void note_arena_region_disposition(uint32_t arena_bank, ArenaRegionDisposition what, void *base);

    /**
     * Register this plan as a consumer of every region the bank now publishes.
     *
     * A region whose existing capacity was enough allocates nothing, so it
     * reaches no allocation callback — and a plan that read and wrote it
     * without registering would let a later growth treat those bytes as free
     * to overwrite.
     *
     * @return 0, or PTO_RUNTIME_ERR_INTERNAL when a reference could not be
     *         recorded — refused rather than silently unprotected
     */
    int reference_bank_arenas(RegionBanks banks, const ArenaRegionRequest *requests, std::size_t count);

    /** Record one acquisition the transaction in flight on this thread caused. */
    void record_workspace_claim(void *base, bool was_region_backing);
    /** Give back every reference this thread's abandoned transaction took. */
    void rollback_workspace_claims();
    /** Adopt this thread's claims as the regions' live references. */
    void commit_workspace_claims();
    /** Whether a waiting plan may not yet try again. */
    bool growth_still_blocked(uint32_t pipeline_slot, AutoAdmissionState::Phase phase);
    /** Take the context's growth permission, or report that a plan must wait. */
    int claim_growth_permission(uint32_t pipeline_slot, std::uint64_t run_epoch, AutoAdmissionState::Phase phase);
    /** Turn a refused growth into a bounded wait on named consumers, or a failure. */
    int report_growth_refusal(
        uint32_t pipeline_slot, AutoAdmissionState::Phase phase, std::size_t shortfall, GrowthAttempt outcome
    );
    /** Whether any run holding the native execution claim is this epoch. */
    bool native_run_is_live(std::uint64_t run_epoch) const;
    /** Withdraw a slot's saved graph plan without freeing its storage. */
    void invalidate_graph_staging(uint32_t pipeline_slot);

    /**
     * Configure STARS op execution timeout (once per DeviceRunner lifetime).
     *
     * Called on first device attach to set the hardware-level AICore op
     * execution timeout via `aclrtSetOpExecuteTimeOutV2`. The actual
     * timeout may differ from the requested value due to hardware timer
     * granularity.
     */
    int configure_aicore_op_timeout();

    int register_callable_on_device(int32_t callable_id, rtStream_t control_stream);

    /**
     * Deploy and register the AICPU runtime SO and resolve its entry handles.
     * Requires a live control stream. Reads `aicpu_so_binary_` /
     * `dispatcher_so_binary_` off the runner; releases both host buffers on
     * success. Device-side initialization is a separate operation.
     *
     * @return 0 on success, error code on failure.
     */
    int ensure_aicpu_runtime_registered(rtStream_t control_stream);

    /**
     * Run `simpler_aicpu_init` and wait for completion on the control stream.
     * Latches the device id, log config and provisioned async-DMA workspace
     * addresses into the resident AICPU SO globals. Requires registered AICPU
     * entry handles; `aicpu_initialized_` is set only after synchronization
     * succeeds.
     *
     * @return 0 on success, error code on failure.
     */
    int ensure_aicpu_initialized(rtStream_t control_stream);

    /**
     * Provision the async-DMA workspaces this Worker asked for (see
     * `set_dma_workspace_request`) and record their device addresses in
     * `dma_workspace_addr_`, ready for `ensure_aicpu_initialized()` to
     * publish. Idempotent: a runner that already holds a provider handle, and
     * one whose request declined the only declinable engine on a device that
     * supports nothing else, both no-op. The handle is released by
     * `finalize_common()`, including on a later step's failure.
     *
     * @return 0 on success, negative on unsupported/failed provisioning.
     */
    int ensure_dma_workspace_provisioned();

    /**
     * Walk the SDMA control path once, after `ensure_aicpu_initialized()` has
     * published the workspace addresses. No-op without a provisioned workspace.
     * One-shot via `sdma_warmed_`, which also releases the warmup ELF bytes.
     *
     * @return 0 on success or a skipped warmup, error code when the warmup
     *         faulted the card.
     */
    int ensure_dma_workspace_warmed();

    /**
     * Query the maximum block_dim the stream can host.
     *
     * Uses `aclrtGetStreamResLimit(CUBE_CORE / VECTOR_CORE)` and
     * returns `min(cube / AIC_PER_BLOCKDIM, vector / AIV_PER_BLOCKDIM)`,
     * capped by `PLATFORM_MAX_BLOCKDIM`. Falls back to the static cap
     * when the query is unavailable or reports no cores.
     *
     * If non-null, `out_cube` / `out_vector` receive the raw ACL limits
     * when the query succeeded, or 0 when it failed. Callers use this
     * to distinguish the ACL-unavailable fallback path from the
     * success path in error logs.
     */
    int query_max_block_dim(rtStream_t stream, uint32_t *out_cube = nullptr, uint32_t *out_vector = nullptr);

    // ---- execution sub-sequence helpers ---------------------------------
    //
    // Each arch keeps the heavily-divergent middle (register
    // address setup, profiling flag building, init_*, collector start /
    // teardown, dep_gen, ffts setup, kernel launches). These helpers
    // cover the byte-identical sub-sequences at the head and tail.

    /**
     * Validate the caller's `launch_aicpu_num` against
     * `PLATFORM_MAX_AICPU_THREADS`. Returns 0 on success, -1 on
     * out-of-range with a logged error.
     */
    int validate_launch_aicpu_num(int launch_aicpu_num);

    /**
     * Resolve the active AICPU thread count for partial-good tolerance.
     * requested == 0 means auto (use arch_default = 1 orch + N sched); the
     * result is clamped to `usable` (the probed AICPU count — PG/OS cores are
     * absent from OCCUPY) so a degraded die runs with fewer schedulers, and
     * returns <0 if usable < 2 (need >=1 orch + >=1 sched). Returns the active
     * total otherwise.
     */
    int resolve_aicpu_thread_num(int requested, int usable, int arch_default);

    /**
     * Prepare the device-phase/task-timing buffer for one run, in that run's
     * pipeline slot. Capture-disabled runs publish a null device base.
     * Enabled runs allocate lazily and snapshot a full reset into pending
     * launch metadata. Publication queues the reset before either kernel;
     * its failure rejects launch. Allocation failure disables timing only.
     */
    int ensure_device_wall_buffer(uint32_t pipeline_slot, KernelArgsHelper &kernel_args);

    /**
     * Preserve this run's identity and bind private result backing when requested.
     * Kernel diagnostics-off calls have no record. Program and requested Kernel
     * calls initialize lazily. Native diagnostic capture prepares its result
     * backing before recording. Reuse preserves any existing replay evidence.
     */
    int ensure_device_run_result_region(
        const NativeRunIdentity &identity, KernelArgsHelper &kernel_args, const DfxRunConfig &dfx
    );

    /**
     * Resolve and reserve this run's chip-swimlane terminal-snapshot bank, and
     * return its device address for KernelArgs.
     *
     * The bank is the slice of the collector's retained region into which each
     * producer copies its settled record totals at its last flush, so those
     * totals survive the next run's counter reset. Indexed by the run's actual
     * pipeline slot; returns 0 whenever no bank can be resolved (swimlane off,
     * collector not initialized, slot out of range, or no run identity), which
     * the device reads as "publish no snapshot".
     *
     * Diagnostic-only and never a prepare failure: a run with no bank simply
     * reports no retained snapshot, and the existing reconcile remains the
     * authoritative accounting either way.
     */
    int bind_dfx_execution(KernelArgs &args, uint32_t features);
    int open_dfx_execution(const KernelArgs &args);
    int settle_dfx_execution(PreparedExecution &prepared, bool device_execution_complete);
    const DfxExecutionEndRecord *program_dfx_end(const PreparedExecution &prepared) const;
    uint64_t arm_chip_swimlane_run_terminal_bank(uint64_t recording_key);

    /**
     * Resolve this run's block_dim: every cluster the device has, i.e.
     * the cached `max_block_dim_`. A run is never narrower than the
     * device — orchestration sizes its cohorts from
     * `rt_available_cluster_count()` instead.
     *
     * Reads the cached ceiling only — no ACL call, so it is safe to run
     * at bind time, before any stream work for the run.
     *
     * Returns the resolved block_dim on success, -1 if the ceiling was
     * never latched. The value is latched into runner execution state only
     * when the prepared Runtime is launched.
     */
    int resolve_block_dim();

    /**
     * Wait for an explicit AICPU/AICore stream pair (AICPU first) with the
     * resolved stream-sync timeout. Distinguishes the timeout sentinel
     * `ACL_ERROR_RT_STREAM_SYNC_TIMEOUT` with a stream-id and (device,
     * block_dim) context in the log. Returns the first non-zero rc encountered.
     *
     * Waits for everything queued on the pair, so a run's own completion is
     * established by `wait_run_fence` below instead. This stays the bounded
     * wait for work no boundary covers, and the call `wait_run_fence` reads the
     * device's verdict with once completion is settled.
     */
    int sync_stream_pair(rtStream_t aicpu_stream, rtStream_t aicore_stream);

    // ---- Per-run completion fences ---------------------------------------
    //
    // A stream query or stream wait answers a question about a queue, so it
    // covers everything queued on it. These helpers answer the same question
    // about one run, from the two boundary events that run recorded after its
    // own kernels. See host/run_completion_fence.h for the ownership model and
    // docs/design/run-completion-fence.md for why each fallback below exists.

    /** One pipeline slot's fence. Slots are indexed as everywhere else. */
    RunCompletionFence &run_fence(uint32_t pipeline_slot) { return *submission_storage_[pipeline_slot]->fence; }

    /** Prepare Simpler-owned registration and events, without binding or submitting a run. */
    int prepare_submission_resources(const PreparedExecution &prepared);

    /**
     * Take this run's slot fence, committing its events. Belongs in the launch
     * arming prologue: creation can fail, and there it fails while the run has
     * still submitted nothing and can roll back.
     */
    int arm_run_fence(const PreparedExecution &prepared);
    int queue_run_entry(PreparedExecution &prepared, LaunchProgressSink &sink, std::function<int()> after_publish = {});
    int queue_caller_exit(const PreparedExecution &prepared);
    RunStreams borrowed_run_streams() const;

    /**
     * Record one stream's completion boundary, immediately after that stream's
     * kernel submission was accepted. Notes the submission first, so a record
     * failure cannot be mistaken for a kernel that never launched.
     */
    int record_run_boundary(
        const PreparedExecution &prepared, RunCompletionFence::StreamRole role, int32_t known_stream_id = -1
    );

    /**
     * Query this run's boundaries without waiting, as one of the
     * SIMPLER_NATIVE_RUN_POLL_* values.
     *
     * A run holding submitted work that no boundary covers cannot be decided
     * from its own events, so it falls back to querying the streams — the
     * queues are the only remaining evidence, and a partial launch is not a
     * path that has a successor queued behind it.
     *
     * Event completion is only a physical fact. It never caches a semantic
     * result or reads a private terminal record.
     */
    int poll_run_fence(const PreparedExecution &prepared);

    /**
     * Observe this call's original stream pair under the resolved timeout.
     * A zero return proves stream quiescence and success of that observation;
     * a nonzero return alone proves neither. Private result data supplies only
     * optional error detail after a failed stream observation.
     */
    int wait_run_fence(PreparedExecution &prepared);

    /**
     * Give up this run's arming. Idempotent and a no-op for a run that never
     * armed, so every teardown path may call it.
     */
    void retire_run_fence(const PreparedExecution &prepared) noexcept;

    // ---- Queued waits on this run's boundaries ---------------------------
    //
    // A run whose whole operator is one boundary queues a wait for its own
    // AICore boundary ahead of recording its AICPU one, and a joined successor
    // queues a wait for that AICPU boundary. Both are references on this run's
    // fence, and both must be discharged before the fence may retire. See
    // host/queued_stream_waits.h for the evidence each one takes.

    /**
     * Reserve this run's own intra-run wait and hand back its AICore boundary
     * event. The wait is queued by the caller into this run's AICPU stream,
     * ahead of the AICPU boundary record that then covers the whole operator.
     */
    int open_own_boundary_wait(const PreparedExecution &prepared, void **core_done_out);

    /**
     * Reserve a joined successor's cross-run wait and hand back the
     * predecessor's whole-operator boundary event.
     *
     * Refuses unless this run carries a join naming a predecessor whose fence
     * still owns that identity and has recorded the boundary, which is what
     * makes a queued wait unable to name an event nothing will record. It also
     * refuses unless that predecessor published a whole-operator boundary: its
     * AICPU boundary alone leaves the AICore kernel's tail uncovered, so a wait
     * on it would order the successor ahead of work still running.
     */
    int open_cross_run_wait(const PreparedExecution &prepared, void **predecessor_boundary_out);

    /**
     * Publish that this run's AICPU boundary covers its whole operator, which is
     * what makes the run joinable. Called once the intra-run wait is committed
     * and the boundary behind it recorded — never on a launch that skipped or
     * failed either step, so a run whose construction degraded is simply not
     * joined rather than joined unsafely.
     */
    void note_whole_operator_boundary(const PreparedExecution &prepared);
    /** Withdraw that publication as the run ends. */
    void clear_whole_operator_boundary(const PreparedExecution &prepared) noexcept;

    /** Promote a queued wait, or drop one that was never queued. */
    int commit_boundary_wait(QueuedStreamWaits::Shape shape, const PreparedExecution &prepared);
    int revoke_boundary_wait(QueuedStreamWaits::Shape shape, const PreparedExecution &prepared);

    /**
     * Record the proof event of this run's cross-run wait into the stream that
     * holds the wait. A failure costs only the cheap proof: the wait is queued,
     * and the reference falls back to the quiescence rung at discharge.
     */
    int record_cross_run_proof(const PreparedExecution &prepared, rtStream_t waiter_stream);

    /**
     * Retire every wait naming a boundary of this run, before anything it owns
     * is released.
     *
     * `boundaries_complete` is the caller's own observation that this run's two
     * boundaries completed. The rungs are tried in order: the run's own
     * boundaries, then a cross-run wait's proof event, then a stream-pair
     * synchronize this call itself issues. Exhausting them leaves a queued wait
     * naming an event that must not be destroyed, so the device is recovered or
     * marked unusable and the first error is returned.
     */
    int discharge_boundary_waits(const PreparedExecution &prepared, bool boundaries_complete);
    int poll_boundary_waits(const PreparedExecution &prepared);

    /** The same ladder from a path that cannot report, poisoning on failure. */
    void discharge_boundary_waits_noexcept(const PreparedExecution &prepared, bool boundaries_complete) noexcept;

    /**
     * Take this runner's reference on the process's exception-notification
     * callback, once. Idempotent: the slot is process-global and refcounted
     * elsewhere, so a runner holds at most one reference no matter how often
     * its device bring-up runs.
     */
    int acquire_device_fault_monitor();

    /** Return this process's monitor, dropping any inherited reference after a fork. */
    DeviceFaultMonitor *fault_monitor_if_held() noexcept;

    /** Drop it. A no-op for a runner that never took one. */
    void release_device_fault_monitor() noexcept;

    /**
     * Retire this runner's per-generation fault evidence after a **confirmed**
     * device reset, and re-register the callback if this runner holds the monitor.
     *
     * Named for the retirement because that is the part this always does. A
     * runner whose `acquire` failed still runs work and still accumulates a
     * generation's stream ids, so the reset has to invalidate them whether or not
     * a callback was ever installed — the monitor's own fence is the conditional
     * half. Whether a registration survives a force reset is unmeasured, so it is
     * remade rather than assumed either way; registering twice is harmless.
     *
     * Returns the monitor's re-install rc, or 0 when no monitor is held.
     */
    int retire_device_generation_after_confirmed_reset() noexcept;

    /**
     * Read and reduce this slot's device-phase/task-timing records after stream
     * sync, into that slot's `DeviceRunTiming`. A D2H failure is a soft warning
     * and leaves the record zeroed, as do a capture-disabled run, a missing
     * buffer, and a run whose arming failed — the launch path continues after a
     * failed arm, and that run has no stamps of its own to read.
     */
    void read_device_wall_ns(uint32_t pipeline_slot);

    /**
     * H2D the Runtime struct via the supplied per-execution kernel arguments. Log config
     * and device ordinal are NOT published here: they are per-device invariants
     * latched once into the AICPU SO globals by `simpler_aicpu_init`
     * (`ensure_aicpu_initialized`) at device init, not carried per-run on
     * KernelArgs.
     *
     * @return 0 on success, the underlying prepare/publish rc on failure.
     */
    int init_runtime_args_with_metadata(Runtime &runtime, KernelArgsHelper &kernel_args, SlotPersistentArgs &slot);

    /**
     * Open this run's collection window on the four shared diagnostics
     * collectors (`chip_swimlane_collector_`, `dump_collector_`,
     * `pmu_collector_`, `scope_stats_collector_`) that it enables, and start
     * their mgmt + poll threads. Each block is gated on `dfx`, this run's own
     * configuration, not on the runner's members.
     *
     * Non-retained windows clear previous host records and counters at launch,
     * under the execution claim. Retained admission keeps predecessor records
     * in their own buckets. Swimlane device level comes from this invocation's
     * descriptor; other collectors retain their own publication protocols.
     *
     * Each spawned thread is bound to `device_id_` via `create_thread`.
     *
     * Subclasses with arch-specific collectors (`dep_gen_collector_`) call
     * this helper and then open and start their own. The sim base carries the
     * same split.
     *
     * Returns non-zero when a collector that retains runs would not admit this
     * one. Nothing execution-visible has been submitted at that point, so the
     * caller propagates the rc and the run is rolled back rather than collected
     * by the destructive single-run path.
     *
     * `admission` receives which owner declined and whether re-attempting
     * could change the answer, so the caller can park on the credit signal
     * instead of failing a run whose capacity is merely in use. It also
     * carries the credit generation read *before* the first owner was asked,
     * which is what closes the lost-wakeup window: a release landing between
     * the read and the caller's wait has already advanced past it.
     *
     * All or nothing. An owner that declines after earlier owners admitted
     * gives their admissions back before this returns, including when an
     * exception unwinds through it, because a run admitted to some owners and
     * not others would hold their slots with no boundary to retire them.
     */
    /**
     * The outcome of one all-or-nothing admission attempt.
     *
     * `owner` names the collector that declined and is a literal with static
     * storage, so it outlives the attempt and can be logged or stored on the
     * run without copying.
     */
    struct DiagnosticAdmission {
        simpler::dfx::runs::AdmissionRefusal refusal{simpler::dfx::runs::AdmissionRefusal::None};
        const char *owner{nullptr};
        uint64_t credit_generation{0};
    };

    int start_shared_collectors_for_run(
        const DfxRunConfig &dfx, uint64_t run_epoch, const RunLocalDfxMetadata &run_metadata,
        DiagnosticAdmission *admission = nullptr
    );

    /**
     * Undo one refused admission attempt without waking its own retry.
     *
     * The withdrawal below, with this thread's own capacity returns suppressed
     * and a genuine non-restoration — a quarantine, a fatal owner — published
     * instead. Every path that declines an admission after an earlier owner
     * took one goes through here rather than calling the withdrawal directly;
     * the post-launch withdrawal of a run that submitted nothing deliberately
     * does not, because that run held its admission while others observed it
     * taken.
     */
    void undo_admission_attempt(const DfxRunConfig &dfx, uint64_t run_epoch, uint64_t chip_recording_key) noexcept;

    /**
     * Give back what `start_shared_collectors_for_run` admitted for a run that
     * ended up submitting nothing.
     *
     * Call this on, and only on, a launch transaction that reached
     * `LaunchProgress::NotStarted`: a partial or ambiguous submission may have
     * left a device-side producer writing into that run's slot, and nothing may
     * be freed under it. A no-op with retention off, and a no-op for a run that
     * was never admitted, so a failure before admission cannot reach a
     * predecessor's records.
     *
     * Returns whether every owner's slot is back, which is what separates a
     * restoration — the state every waiter already saw — from a quarantine,
     * where the capacity they saw is gone for good and they must be told.
     */
    bool withdraw_unlaunched_collectors_for_run(
        const DfxRunConfig &dfx, uint64_t run_epoch, uint64_t chip_recording_key
    ) noexcept;

    /**
     * Close one run's PMU window: either today's drain and reconcile, or, when
     * PMU retains runs, the claim-time snapshot that hands the epoch to its
     * background writer.
     *
     * `device_producers_stopped` settles this run's terminal bank on the
     * failure path and nothing else; see
     * `simpler::dfx::runs::settle_failed_run_terminal_bank`. This base never
     * passes it: a real device's producers do not become observable from a host
     * teardown, which is the same reason its swimlane close states `false`.
     */
    void close_pmu_run_boundary(
        const DfxRunConfig &dfx, uint64_t run_epoch, bool device_execution_complete, bool device_producers_stopped
    );
    void close_scope_stats_run_boundary(
        const DfxRunConfig &dfx, uint64_t run_epoch, bool device_execution_complete, bool device_producers_stopped
    );

    /**
     * Close one run's ArgsDump window: either today's quiesce, reconcile and
     * export, or, when ArgsDump retains runs, the claim-time terminal read,
     * processing proof and leftover decision that hand the run to its
     * background writer.
     *
     * Returns non-zero only on the retained path, when that proof did not land
     * inside the execution claim. Nothing unproved was read and no unprocessed
     * payload was acknowledged, so the producer's own barrier still protects
     * the arena — but the caller owes an error rather than a run that quietly
     * publishes an incomplete file.
     */
    int close_args_dump_run_boundary(
        const DfxRunConfig &dfx, uint64_t run_epoch, bool device_execution_complete, bool device_producers_stopped
    );

    /**
     * Close the shared diagnostic boundaries after completion or failure.
     * Each block is gated on this run's `dfx`. ArgsDump uses its proof-aware
     * ordinary close or retained settlement. Swimlane exports JSON via
     * read_phase_header_metadata + export_swimlane_json; PMU reconciles;
     * ScopeStats writes JSONL under its own boundary policy.
     *
     * Subclasses with arch-specific collectors (`dep_gen_collector_` + its
     * `dep_gen_replay_emit_deps_json` export) inline their own teardown after
     * calling this helper. The sim base carries the same split.
     *
     * `run_epoch` identifies the run whose retained terminal snapshot is read
     * back, which happens only when `device_execution_complete` says the caller
     * observed this run's completion fence.
     */
    /**
     * Returns non-zero when a collector's close reports an ownership failure
     * or required ordinary publication fails. A caller folds it
     * into its own rc behind any device error, which stays the more useful
     * diagnosis.
     */
    int teardown_shared_collectors_after_run(
        const DfxRunConfig &dfx, uint32_t pipeline_slot, uint64_t run_epoch, uint64_t chip_recording_key,
        bool device_execution_complete
    );

    /**
     * The core and AICPU-thread counts a resident collector's pools were built
     * for.
     *
     * Collector pool topology is derived from those counts: buffer seeding
     * covers pools [0, aicpu_thread_num), and a core's recycled lane is
     * `(core / PLATFORM_CORES_PER_BLOCKDIM) % aicpu_thread_num`. A collector
     * that stays initialized across runs therefore holds pools shaped for the
     * run that built them, so a later run with different counts must rebuild
     * them rather than reuse pools whose lanes it maps differently.
     */
    struct CollectorShape {
        bool latched{false};
        int num_aicore{0};
        int aicpu_thread_num{0};
        int launch_aicpu_num{0};
    };

    /**
     * True once collectors are built and this run's counts differ from theirs,
     * i.e. their pools must be released and rebuilt before this run seeds them.
     *
     * The release frees device memory the collectors are holding, so it is only
     * safe while no other run is executing against them. Nothing here enforces
     * that. Ordinary arming holds the execution claim; cold diagnostic arming
     * instead holds native_run_mu_ with no claim active until its retained
     * window pins the shape. Both exclude a new execution during pool rebuild.
     */
    bool collector_shape_is_stale(int num_aicore, int aicpu_thread_num, int launch_aicpu_num) const {
        return collector_shape_.latched &&
               (collector_shape_.num_aicore != num_aicore || collector_shape_.aicpu_thread_num != aicpu_thread_num ||
                collector_shape_.launch_aicpu_num != launch_aicpu_num);
    }

    void latch_collector_shape(int num_aicore, int aicpu_thread_num, int launch_aicpu_num) {
        collector_shape_ = CollectorShape{true, num_aicore, aicpu_thread_num, launch_aicpu_num};
    }

    /** Called by the subclass's finalize_collectors(): no pools are built now. */
    void clear_collector_shape() { collector_shape_ = CollectorShape{}; }

    CollectorShape collector_shape_{};

    /**
     * Shared cleanup body called by each arch subclass's `finalize_impl()`.
     * The subclass handles: (a) thread attachment, (b) any
     * arch-specific collector teardown (e.g. a2a3's `dep_gen_collector_`),
     * and (c) the arch-specific device reset (a2a3's ACL/rt branch vs
     * a5's `rtDeviceReset`). Everything else lives here:
     *
     *   - rtStreamDestroy for both persistent streams
     *   - aicore_bin_handle_ + aicpu_runtime_registered_ reset
     *   - chip_callable_buffers_ free + clear
     *   - callables_ dlclose-on-hbg + clear + aicpu counter reset
     *   - 3 arenas release + cached size reset
     *   - device_wall_dev_ptr_ free (before mem_alloc_.finalize)
     *   - mem_alloc_.finalize
     *   - block_dim_, aicore_kernel_binary_ reset
     *
     * Device-wall free order is normalized to "before mem_alloc_.finalize"
     * (matching the prior a5 ordering). The prior a2a3 ordering freed it
     * AFTER `mem_alloc_.finalize` + `rtDeviceReset`, which routed through
     * an already-finalized allocator on a torn-down device context — a
     * latent UAF / no-op. This refactor fixes that.
     *
     * @return 0 on success, first nonzero rc encountered otherwise.
     */
    int finalize_common();
    int recover_failed_close(int rc);

    void release_graph_staging();

    // After retired generations have drained, release the current shared block.
    int release_scheduler_state_storage();

    /**
     * Forget active and retired scheduler backing after a confirmed reset.
     *
     * The fatal counterpart of release_scheduler_state_storage(): a force reset
     * has already invalidated the device generation these addresses belong to,
     * so the host-side bookkeeping and staging are dropped and no allocator or
     * device function is entered.
     */
    void abandon_scheduler_state_storage();

    /** Drop every retained host SM mirror, returning its pages to the allocator. */
    void release_sm_mirrors();
    void release_run_image_stagings();

    /**
     * Clear host-side ownership after a fatal device failure without issuing
     * per-resource RTS calls. The caller must first attempt a force reset.
     */
    int abandon_common_after_device_failure();

    int finalize_common_impl(bool abandon_device_resources);

    /**
     * Validate the callable selected by bind against this runner's registry.
     * Registration owns the orchestration code: host-side for HBG and
     * device-side for TMR. This check neither loads code nor changes Runtime.
     */
    int validate_active_callable(const Runtime &runtime) const;

    // ---- Group D state shared by both a2a3 and a5 -------------------------
    //
    // Chip-callable buffer pool. Keyed by FNV-1a 64-bit content hash of
    // the ChipCallable bytes. Each entry owns one device GM allocation
    // holding the entire ChipCallable buffer (header + storage_, with
    // each child's resolved_addr_ fixed up to its post-H2D device
    // address) followed by that callable's function tables. Identical buffer
    // bytes share one entry across cids; refcount drops on unregister and
    // finalize bulk-frees any leftovers.
    struct ChipCallableBuffer {
        uint64_t chip_dev{0};       // aligned device GM address of the ChipCallable header
        void *alloc_base{nullptr};  // raw device allocation returned by mem_alloc_.alloc()
        size_t total_size{0};       // byte size of the device allocation, alignment headroom and tables included
        int refcount{0};
        // The entry exists only so a release whose free failed still has an
        // owner to retry through, and names no callable a caller may use: its
        // contents either never reached the device or are already released. The
        // dedup lookup skips it, and finalize retries the free.
        bool release_pending{false};
        // The callable's func_id -> CoreCallable object address table, dense
        // over [0, table_len) and the host source the device copy was made
        // from. `table_len` is one past the callable's largest child func_id,
        // never CHIP_MAX_FUNC_ID: the content hash covers the child func_ids
        // and offsets, so every cid sharing this entry has exactly this table.
        std::vector<uint64_t> object_table;
        std::vector<CoreInputCacheProof> input_cache_proofs;
        uint64_t object_table_dev{0};
        // The same domain resolved to kernel-entry addresses, present only on a
        // runtime whose device scheduler dispatches from them.
        uint64_t entry_table_dev{0};
        uint32_t table_len{0};

        void *allocation_ptr() const noexcept {
            return alloc_base != nullptr ? alloc_base : reinterpret_cast<void *>(chip_dev);
        }
    };
    std::unordered_map<uint64_t, ChipCallableBuffer> chip_callable_buffers_;

    // Per-callable_id registered state.
    //
    // `callables_` maps the caller-stable callable_id to the chip buffer
    // lease, orch SO slice + symbol names needed to launch it.
    // `aicpu_seen_callable_ids_` tracks which ids have completed a successful
    // AICPU SO load for the monotonic dlopen counter.
    struct CallableState {
        std::shared_ptr<const PreparedRunResources::CallableUse> use =
            std::make_shared<PreparedRunResources::CallableUse>();
        uint64_t residency_generation{0};
        // trb path (AICPU dlopens orch SO from device buffer)
        // Orchestration ELF Build-ID returned by callable_hash(); distinct from
        // chip_buffer_hash, which keys the retained buffer.
        uint64_t hash{0};
        uint64_t chip_buffer_hash{0};
        uint64_t aicore_image_hash{0};
        uint64_t dev_orch_so_addr{0};
        size_t dev_orch_so_size{0};
        std::string func_name;
        std::string config_name;
        // common
        std::vector<ArgDirection> signature;
        // hbg path (host already dlopen'd the orch SO)
        void *host_dlopen_handle{nullptr};
        void *host_orch_func_ptr{nullptr};
        bool calendar_pgo_disabled{false};
        std::shared_ptr<void> calendar_cache;
        std::shared_ptr<void> graph_config_structures;
    };
    std::unordered_map<int32_t, CallableState> callables_;
    // Held by every registration/unregistration entry point and by
    // finalize_device. It makes an auto-ID scan and its claim atomic against
    // an explicit-ID claim of the same slot; runs, initialization and destroy
    // are serialized by their callers instead.
    std::mutex callable_registration_mu_;
    bool calendar_pgo_disabled_{false};
    uint64_t next_callable_generation_{1};
    // Opaque provider handle from dma_workspace_provision(), owned for the
    // Worker's life and released by finalize_common(). Null unless the Worker
    // was created with SDMA enabled; failed provisioning can retain an owner
    // without publishing any usable workspace address.
    void *dma_workspace_handle_{nullptr};
    bool dma_workspace_failed_{false};
    // Provisioned async-DMA workspace device addresses, indexed by
    // DmaWorkspaceKind. Published into InitArgs by ensure_aicpu_initialized()
    // so the resident AICPU SO latches them into g_dma_workspace_addr; the
    // scheduler prefills each core's GlobalContext from there. All-zero until a
    // Worker opts into SDMA via set_dma_workspace_request().
    uint64_t dma_workspace_addr_[DMA_WORKSPACE_KIND_COUNT]{};
    // This Worker's async-DMA request, recorded by set_dma_workspace_request()
    // before device bring-up. `sdma_warmup_binary_` is released once
    // ensure_dma_workspace_warmed() has consumed it.
    bool sdma_requested_{false};
    bool sdma_warmed_{false};
    std::vector<uint8_t> sdma_warmup_binary_;
    std::unordered_set<int32_t> aicpu_seen_callable_ids_;
    // Monotonic count of successful AICPU dlopens (incremented after prewarm
    // or first-run fallback succeeds; never decremented). Diverges from
    // aicpu_seen_callable_ids_.size() once any cid is unregistered and
    // re-registered. Exposed via `aicpu_dlopen_count()` for tests.
    size_t aicpu_dlopen_total_{0};
    // Monotonic count of host-side dlopens triggered (incremented on
    // every `record_host_orch_callable` call; never decremented).
    // Same re-register semantics as `aicpu_dlopen_total_`, but for hbg
    // variants.
    size_t host_dlopen_total_{0};
    // Written on the bind path, read by the caller's thread.
    std::atomic<uint32_t> last_scheduler_runtime_mode_{0};
    std::atomic<size_t> scheduler_mode_publish_total_{0};
    enum class NativeRunPreparationState { Preparing, Prepared };
    struct NativeRunReservation {
        const void *owner{nullptr};
        uint32_t pipeline_slot{0};
        uint32_t arena_bank{0};
        bool permits_prepared_successor{false};
        bool independent_preparation{false};
        NativeRunPreparationState preparation_state{NativeRunPreparationState::Preparing};
        NativeRunIdentity identity{};
    };
    const std::shared_ptr<UrmaCommContext> urma_comm_ = std::make_shared<UrmaCommContext>();
    mutable std::mutex native_run_mu_;
    RunResourceSlots<NativeRunReservation> native_run_reservations_;
    struct NativeRunObservation {
        enum class Kind { RunOwner, FrameworkBinding };
        Kind kind{Kind::RunOwner};
        const void *owner{nullptr};
        RunStreams streams{};
        bool caller_owned{false};  // Payload, not part of the observation identity.
        bool operator==(const NativeRunObservation &other) const {
            return kind == other.kind && owner == other.owner && streams.aicpu == other.streams.aicpu &&
                   streams.aicore == other.streams.aicore;
        }
    };
    struct NativeRunObservationHash {
        size_t operator()(const NativeRunObservation &value) const {
            const auto first = std::hash<const void *>{}(value.owner);
            const auto cpu = std::hash<const void *>{}(value.streams.aicpu);
            const auto core = std::hash<const void *>{}(value.streams.aicore);
            return first ^ (cpu << 1) ^ (core << 2) ^ static_cast<size_t>(value.kind);
        }
    };
    std::unordered_set<NativeRunObservation, NativeRunObservationHash> native_run_observations_;
    std::optional<uint64_t> terminal_close_generation_;
    struct NativeRunClaim {
        const void *owner{nullptr};
        NativeRunIdentity identity{};
    };
    // The runs holding the native execution claim, in the order they took it.
    //
    // The claim stays exclusive by default. A second holder is admitted only to
    // a caller that presents a `NativeRunJoin` naming the newest holder and its
    // identity, which is why the identity is recorded here rather than only the
    // owner pointer: the array bounds the resource, and the recorded identity is
    // what makes "this successor was ordered behind exactly that predecessor" a
    // checked fact instead of an inference from a free slot.
    //
    // A predecessor keeps its claim until it finalizes, and a release names the
    // run that is leaving, so an out-of-order release — a fast successor
    // finishing first — removes only its own entry and preserves the order of
    // the rest.
    RunResourceSlots<NativeRunClaim> active_native_runs_;
    size_t active_native_run_count_{0};
    // How many run-resource sets every per-set container above holds. Written
    // last by `commit_run_resources`, so until a grant is published every bound
    // check still answers for the previous one.
    size_t granted_run_resource_sets_{0};

    /** Index of `owner` among the claim holders, or the array size when absent. */
    size_t native_run_claim_index(const void *owner) const;

    // ---- State shared by both a2a3 and a5 ---------------------------------
    //
    // Which device this context is on — not a claim of ownership, which the
    // execution-mode latch carries instead. Written once before any prepare,
    // execution or collector thread attaches: `attach_current_thread` writes
    // it for a program context and `adopt_borrowed_device` for a kernel one, both
    // guarded on the still-unset value, so repeated same-value writes from
    // later-attaching threads cannot race.
    int device_id_{-1};
    // This context's execution identity. Write-once: the first init entry to
    // run latches it, and it never changes afterwards.
    // Recorded by `stage_workspace_management` before init and consumed once
    // by `install_staged_workspace`; owns no device resource.
    WorkspaceStagingRequest workspace_staging_;
    // What the last teardown proved; see `teardown_proof.h`. Owns no resource
    // and is never published.
    TeardownProof teardown_proof_{TeardownProof::NotAttempted};
    ExecutionModeLatch execution_mode_latch_;
    bool program_initialized_{false};
    KernelExecutionState kernel_exec_state_;
    Runtime kernel_runtime_;
    int block_dim_{0};
    int cores_per_blockdim_{PLATFORM_CORES_PER_BLOCKDIM};

    // This device's block_dim ceiling and the raw ACL core limits behind it,
    // resolved once against the persistent AICore stream in
    // ensure_device_initialized(). Nothing in this codebase calls
    // aclrtSetStreamResLimit, so the limits hold for that stream's lifetime;
    // finalize_common() clears them along with the stream.
    int max_block_dim_{0};
    uint32_t max_cube_cores_{0};
    uint32_t max_vector_cores_{0};
    HostRuntimeTimeoutConfig timeout_config_{PLATFORM_OP_EXECUTE_TIMEOUT_US, PLATFORM_STREAM_SYNC_TIMEOUT_MS};
    // Owned execution retains the first configuration result until device close.
    int timeout_configuration_rc_{PTO_RUNTIME_ERR_INVALID_STATE};
    std::string initialization_error_;

    // Executor binaries — populated once via `set_executors()` during
    // simpler_init. `aicore_kernel_binary_` is consumed once by
    // `ensure_aicore_binary_registered()` (`rtRegisterAllKernel` returns
    // `aicore_bin_handle_`, cached and reused on every subsequent
    // launch). Caching is required: CANN has no public
    // `rtUnregisterAllKernel`, so re-registering on every run would pin
    // another device-side copy of the ELF and quickly exhaust HBM
    // (manifested in CI as 207001 at `rtKernelLaunchWithHandleV2` with
    // a 507899 cascade at `rtStreamCreate`). `aicpu_so_binary_` is
    // released by `ensure_aicpu_runtime_registered()` after bootstrap;
    // bootstrap is the only consumer and per-task launches go through
    // the cached `rtFuncHandle` on `LoadAicpuOp`, not the host bytes.
    std::vector<uint8_t> aicpu_so_binary_;
    std::vector<uint8_t> aicore_kernel_binary_;
    // AICore kernel handle from `rtRegisterAllKernel` — populated by
    // `ensure_aicore_binary_registered()` and reused
    // across all runs. `nullptr` means not yet registered. Reset to
    // `nullptr` in `finalize()`; CANN releases the device-side state
    // implicitly when the device context tears down.
    void *aicore_bin_handle_{nullptr};
    std::mutex aicore_registration_mutex_;
    // SDMA warmup ELF handle from `rtRegisterAllKernel`, kept separate from
    // `aicore_bin_handle_` because it is a different (vector-only) binary. Only
    // ever registered once, during provisioning. Reset the same way in
    // `finalize()`.
    void *sdma_warmup_bin_handle_{nullptr};
    // Dispatcher SO bytes — populated once via `set_dispatcher_binary()`
    // during simpler_init. Consumed exclusively by
    // `BootstrapDispatcher` during initialization and released by
    // `ensure_aicpu_runtime_registered()` right after. Empty buffer is permitted
    // at init time (callers that drive `ChipWorker.init` without a
    // dispatcher path); `ensure_aicpu_runtime_registered()` then fails fast
    // with a clear message if/when bootstrap is actually attempted.
    std::vector<uint8_t> dispatcher_so_binary_;

    // AICPU op loader — handles dispatcher bootstrap and per-task launches.
    host::LoadAicpuOp load_aicpu_op_;

    MemoryAllocator mem_alloc_;
    // Run-result regions keyed by run epoch, so a successor reusing the slot
    // cannot inherit or overwrite an unobserved predecessor result.
    ReportedPool reported_pool_{mem_alloc_};

    // The device allocations a caller minted through this context, and which
    // runs still hold them — see host/caller_device_buffers.h. Only the
    // caller-facing mint records here, so an address this runner allocated for
    // itself is absent and cannot be named by a run's arguments.
    CallerDeviceBuffers caller_device_buffers_;

    // One budget and one ownership ledger for this context's workspace
    // regions. Off unless a caller latches a budget.
    WorkspaceManager workspace_;
    // Which slots have proved they can carry a run, who may grow now, and what
    // each saved plan is waiting for. Holds no byte figure: whether a request
    // fits is the allocator's answer, reported here only as a proof or a
    // refusal. Empty and inert unless a context asks for automatic admission.
    AutoAdmissionState auto_admission_;

    // Host mappings of child-memory allocations a host-side orchestrator has
    // touched — see HostApi acquire_child_memory_host_view. Keyed by allocation
    // base and dropped by that allocation's free, which is what keeps a cached
    // host VA from outliving its pages.
    ChildMemoryHostViewCache child_memory_host_views_;
    // Retained temporary buffer for device arguments, one per pipeline slot
    // (see HostApi get/set_retained_temp_buffer). Just a remembered
    // {addr, size} that the slot reuses across its runs and finalize frees;
    // the grow/slice logic lives in utils/retained_temp_bump.h.
    RunResourceSlots<std::shared_ptr<PreparedRunResources::TemporaryStorage>> temporary_storage_;
    std::vector<std::shared_ptr<PreparedRunResources::TemporaryStorage>> retired_temporary_storage_;
    int detach_retained_temporary(uint32_t slot);
    struct StagingRequest {
        WorkspaceManager::RegionKey region;
        size_t bytes;
        void **address;
    };
    int
    acquire_managed_staging(uint32_t slot, StagingRequest request, void *exclude = nullptr, void **deferred = nullptr);
    void *
    reuse_staging(uint32_t slot, WorkspaceManager::RegionKey target, size_t &capacity, void *exclude, void **deferred);
    int grow_staging(uint32_t slot, WorkspaceManager::RegionKey region, size_t bytes, void **address);
    // One pipeline slot's recorded Graph staging: host bytes the recorders
    // build their objects into and the bind packs into the run's AICPU launch
    // package. Grow-only and content-preserving, because a bind knows the run's
    // total only after every recording has already written its own object into
    // the prefix. No device member: the packed bytes reach the device inside the
    // launch arguments RTS copies, so this slot owns no device Graph block
    // to grow, publish or release.
    struct RetainedGraphStaging {
        std::vector<std::byte> bytes;
    };
    RunResourceSlots<RetainedGraphStaging> graph_staging_;
    struct SchedulerBindRegion {
        AlignedImageStorage host;
        // Holds the chosen generation across bind until the prepared run takes it.
        std::shared_ptr<RetainedSchedulerStorage> device;
    };
    struct SchedulerBindStorage {
        SchedulerBindRegion execution;
        SchedulerBindRegion profiling;
    };
    RunResourceSlots<SchedulerBindStorage> scheduler_state_storage_;
    std::shared_ptr<RetainedSchedulerStorage> shared_scheduler_state_;
    std::mutex calendar_feedback_mutex_;
    std::future<void> calendar_feedback_;
    bool can_start_calendar_feedback_locked() const;
    void drain_calendar_feedback();
    // Host mirror of the runtime shared memory, one retained buffer per pipeline
    // slot — see HostApi acquire_sm_mirror. A host-side orchestrator writes its
    // whole shared-memory image here and the bind ships the live prefix, so the
    // buffer is capacity-sized (tens of MB) and stays mapped across binds: one
    // buffer per slot rather than one per bind, because two binds in different
    // slots are in flight at once. `capacity` counts the raw block, which is over-allocated
    // by the requested alignment so the aligned address handed out has the
    // requested bytes behind it.
    //
    // The block is never value-initialized. The caller's layout is init-on-write
    // and it ships only the prefixes it wrote, so the resident set is the pages a
    // bind touches rather than the whole capacity — which is also why this is not a
    // std::vector: `resize` would zero every page of a capacity the caller writes
    // a fraction of, and would copy the old bytes on growth for a buffer whose
    // contents mean nothing between binds.
    using RetainedSmMirror = AlignedImageStorage;
    RunResourceSlots<std::shared_ptr<void>> orchestration_scratch_;
    RunResourceSlots<std::shared_ptr<void>> prepare_plans_;
    RunResourceSlots<RetainedSmMirror> sm_mirrors_;

    // Host staging for the device execution image, one retained buffer per
    // pipeline slot — see HostApi acquire_run_image_staging. Same block shape
    // and grow-only retention when unreferenced; what differs is
    // what it holds and how long it has to hold it. A bind assembles the
    // bytes here and records where they go; the publication reads them
    // afterwards, so this buffer is what makes the source outlive the
    // preparation. Sized to the image a bind ships rather than to the
    // mirror's capacity. A prepared owner pins this version; the next acquire
    // then takes a separate buffer, including for an equal-size request.
    RunResourceSlots<std::shared_ptr<PreparedRunResources::ImageStorage>> run_image_stagings_;

    // One independently committed set of the three pooled device regions. A
    // run reaches its set through the arena bank its lease selects, so
    // preparing one bank never mutates a region the active run is executing
    // out of. Each region's cached size backs `setup_static_arena`'s "fits" check: a later
    // init asking for an equal-or-smaller layout on an already-committed
    // arena reuses it instead of re-allocating when no prepared owner holds it.
    using ArenaBank = PreparedRunResources::ArenaBank;
    using ArenaRegion = PreparedRunResources::ArenaRegion;
    // Held by pointer because DeviceArena is non-copyable and non-movable, so a
    // bank is constructed in place with its allocator rather than default-built
    // with the rest of its set.
    RunResourceSlots<std::shared_ptr<ArenaBank>> arena_banks_;
    // Fixed shared scratch for a contract whose GM heap is pooled. It is
    // declared after the allocator and ledger it allocates through, so it is
    // destroyed before either of them.
    std::mutex heap_backing_mutex_;
    WorkspaceManager::BackingLease heap_backing_;
    std::shared_ptr<ScratchPool> heap_pool_;
    std::mutex heap_lease_mutex_;
    std::vector<ScratchPool::Lease> heap_leases_;
    mutable std::mutex prepared_storage_mutex_;
    std::vector<PreparedRunResources::RetiredRegion> retired_prepared_regions_;
    std::vector<std::shared_ptr<RetainedSchedulerStorage>> retired_prepared_schedulers_;
    struct PreparedUseRecord {
        NativeRunIdentity identity;
        PreparedRunUse use;
    };
    std::vector<PreparedUseRecord> prepared_uses_;
    // Registered published owners; internal use records never own this lifetime.
    std::vector<std::weak_ptr<const PreparedRunResources>> prepared_resource_owners_;
    bool has_live_prepared_owners_locked() const;
    void note_prepared_waits_consumed(const NativeRunIdentity &identity);
    int reclaim_prepared_storage();
    ArenaBank &arena_bank(uint32_t bank_id) { return *arena_banks_[bank_id]; }

    // The device blocks each pipeline slot reuses across its runs. Committed on
    // a slot's first prepare and released in finalize(), so a steady-state run
    // rewrites their contents instead of reallocating them.
    RunResourceSlots<std::shared_ptr<PreparedSubmissionStorage>> submission_storage_;
    std::vector<std::shared_ptr<PreparedSubmissionStorage>> retired_submission_storage_;
    // Unused generations have no model owner and may be consumed by any slot.
    std::vector<std::shared_ptr<PreparedSubmissionStorage>> spare_submission_storage_;
    int prepare_spare_submission_storage(void *control_stream);
    static std::shared_ptr<PreparedSubmissionStorage> make_submission_storage();
    int release_submission_storage(PreparedSubmissionStorage &storage, bool abandon);

    /**
     * Per-set storage an arch runner owns itself, built but not yet adopted.
     *
     * Opaque to the base, which only carries it from the build phase to the
     * commit phase. A runner with no per-set storage of its own leaves it empty.
     */
    struct ArchRunResourceStaging {
        RunProgressSlots::Storage run_progress;
        RunStreamPair::Storage run_streams;
    };

    /** One built, unpublished grant: every per-set container's new storage. */
    struct RunResourceStaging {
        RunResourceSlots<NativeRunReservation>::Storage native_run_reservations;
        RunResourceSlots<NativeRunClaim>::Storage active_native_runs;
        RunResourceSlots<std::shared_ptr<PreparedRunResources::TemporaryStorage>>::Storage temporary_storage;
        RunResourceSlots<RetainedGraphStaging>::Storage graph_staging;
        RunResourceSlots<SchedulerBindStorage>::Storage scheduler_state_storage;
        RunResourceSlots<std::shared_ptr<void>>::Storage orchestration_scratch;
        RunResourceSlots<std::shared_ptr<void>>::Storage prepare_plans;
        RunResourceSlots<RetainedSmMirror>::Storage sm_mirrors;
        RunResourceSlots<std::shared_ptr<PreparedRunResources::ImageStorage>>::Storage run_image_stagings;
        RunResourceSlots<std::shared_ptr<ArenaBank>>::Storage arena_banks;
        RunResourceSlots<std::shared_ptr<PreparedSubmissionStorage>>::Storage submission_storage;
        RunResourceSlots<NativeRunIdentity>::Storage whole_operator_boundaries;
        RunResourceSlots<DeviceRunTiming>::Storage device_run_timing;
        RunResourceSlots<bool>::Storage device_timing_armed;
        RunResourceSlots<HostPhaseRunState>::Storage host_phase_runs;
        RunResourceSlots<RunResourceCost>::Storage run_resource_costs;
        RunBoundaryLedger::Storage run_boundaries_observed;
        QueuedStreamWaits::Storage queued_waits;
        RunBoundaryMarks::Storage boundary_marks;
        WorkspaceManager::Storage workspace_runs;
        ArchRunResourceStaging arch;
    };

    /** Allocate every per-set resource for `granted`; publishes nothing. */
    RunResourceStaging build_run_resources(size_t granted);
    /** Adopt a built grant by swapping every container. Never throws. */
    void commit_run_resources(size_t granted, RunResourceStaging &&staged) noexcept;

    /**
     * Build whatever per-set storage an arch runner owns itself.
     *
     * Reached from the base's build phase, so a subclass's own tables take part
     * in the same all-or-nothing grant rather than being resized afterwards.
     * Not reached from the constructor — a subclass is not built yet there — so
     * each such owner also default-sizes itself to the standing default.
     */
    virtual ArchRunResourceStaging build_arch_run_resources(size_t granted) {
        (void)granted;
        return {};
    }
    /** Adopt the arch storage built above. Never throws. */
    virtual void commit_arch_run_resources(ArchRunResourceStaging &&staged) noexcept { (void)staged; }
    /** Whether an arch runner's own per-set storage may be replaced right now. */
    virtual bool arch_run_resources_are_replaceable() const { return true; }

    // Every stream wait queued on one of those boundaries, across all slots.
    // One table rather than one per slot: a cross-run wait names two runs, and
    // the entry has to be reachable from the predecessor's drain, which is the
    // side that must not release anything while the wait is live.
    std::unique_ptr<QueuedStreamWaits> queued_waits_;

    // Passive device-timestamp markers at two stream positions the fences bracket. Separate
    // handles with a separate creation flag, because a timestamp needs a capability the
    // completion flag does not promise and the fence contract must not change to borrow it.
    std::unique_ptr<RunBoundaryMarks> boundary_marks_;

    // Which run of each slot has published a whole-operator AICPU boundary, or
    // an empty identity while that slot's run has not. Held beside the claim
    // because it is read by a *successor's* launch to decide whether the run it
    // was ordered behind can be joined at all.
    mutable std::mutex whole_operator_mu_;
    RunResourceSlots<NativeRunIdentity> whole_operator_boundaries_;

    // What this runner's finalize() observed about its own device teardown.
    // Outlives nothing: `copy_teardown_report` must be called while the runner
    // is alive, which is why the C entry sits before context destruction.
    TeardownRecorder teardown_recorder_;

    // Whether this runner holds a reference on the process's fault-notification
    // callback, which process took it, and where this runner has read up to.
    // The read position is per runner rather than per run because the
    // notification carries nothing that could place it on a run.
    //
    // The pid is what a fork makes necessary. The monitor resets itself in the
    // child, so a runner that carried an inherited `held` across the fork would
    // never reacquire — no callback installed for the child, and a read
    // position sitting past the child's freshly zeroed stream, which reports
    // nothing for the rest of that process's life. Every entry point therefore
    // goes through `fault_monitor_if_held()`.
    bool fault_monitor_held_{false};
    long fault_monitor_pid_{-1};
    DeviceFaultNoticeCursor fault_notices_;
    // What the fault channel has said about *this* device, per generation. Its
    // suspicion is one of the two refusals `accepts_new_run` composes; the other
    // is each arch's `device_unusable_`, which `recover_device_or_mark_unusable`
    // sets. The two clear by different routes, and only a confirmed reset retires
    // this one.
    DeviceHealthState device_health_;
    // Driver ids of the streams this device's runs were launched on, captured at
    // boundary-record time. The fault filter reads these rather than asking a
    // handle: it runs at teardown, where a force reset may already have
    // invalidated the handles, and a stream a run used may since have been
    // replaced. Retired with the generation.
    RunStreamIdentities run_stream_ids_;

public:
    /** The persistent device blocks belonging to one pipeline slot. */
    SlotPersistentArgs &slot_persistent_args(uint32_t pipeline_slot) {
        return submission_storage_[pipeline_slot]->args;
    }

protected:
    // The one prebuilt runtime-arena image entry, describing bank 0's region
    // bases. `setup_static_arena` settles it alongside the bank's regions, so a
    // publication that moved a base leaves it invalid and a transaction that
    // changed nothing leaves it answerable.
    PrebuiltRuntimeArenaCache prebuilt_runtime_arena_cache_;
    HostMetadataRegion initialized_arena_image_{};

    // Persistent AICPU / AICore streams created in
    // `initialize_program_device()` and torn down in the subclass's
    // `finalize()`. A2A3 reserves these for bootstrap/control operations and
    // submits runs on its own per-slot stream sets; A5 submits runs on these.
    // `nullptr` before init.
    rtStream_t stream_aicpu_{nullptr};
    rtStream_t stream_aicore_{nullptr};
    // Device-constant AICore MMIO register-address tables: one 8-byte entry per
    // physical sub-core, queried from the driver for `device_id_` and copied to
    // device once per device context. The addresses are a property of the card,
    // not of a run or a pipeline slot, so every run on every slot reads the same
    // table. Committed lazily on the prepare path by the subclass's
    // `ensure_aicore_reg_table` — only the driver query is arch-specific, a2a3
    // mapping two MMIO pages and a5 one — and released in `finalize_common()`,
    // the same window as `device_wall_dev_ptr_`.
    //
    // `*_dev_` is the block's address and `*_committed_` says whether its
    // contents reached the device. They are separate because
    // `init_aicore_register_addresses` records the address before the copy and
    // clears it on failure only when the rollback release succeeded: a retained
    // address is owned but unwritten, so a non-zero address alone does not mean
    // "usable". Release keys on the address; reuse keys on the flag.
    //
    // Ctrl backs `KernelArgs::regs` on both arches. Pmu backs a2a3's
    // `KernelArgs::pmu_reg_addrs` and stays unset on a5, which has no separate
    // PMU register page and reads the Ctrl table instead.
    //
    // Both execution modes retain this table for the context lifetime.
    // A context latches one mode for its
    // whole lifetime, so exactly one of the two owners is ever live.
    uint64_t aicore_ctrl_reg_table_dev_{0};
    uint64_t aicore_pmu_reg_table_dev_{0};
    bool aicore_ctrl_reg_table_committed_{false};
    bool aicore_pmu_reg_table_committed_{false};
    // Platform-level device phase buffer: a header, thread-major phase records,
    // and the optional task-timing tail. Its address rides on
    // `KernelArgs.device_wall_data_base`. AICPU stamps raw sys-counter cycles;
    // subclass drain always pulls back the header + phases after stream sync,
    // and only pulls the tail when the header marks it used.
    //
    // The device buffer belongs to submission_storage_, cached between eager
    // runs but replaced if an older preparation retains it. Host observations
    // below belong to the single run and do not extend that device lifetime.
    // Per-slot readback results; see device_run_timing().
    RunResourceSlots<DeviceRunTiming> device_run_timing_;
    // An accepted publication arms the slot; retirement consumes its result.
    // Preparation cannot overwrite an armed slot. Failed publication leaves it
    // unarmed, so readback cannot misattribute a predecessor's timing.
    RunResourceSlots<bool> device_timing_armed_;
    // Each live call owns its epoch's result lease and optional host read. The
    // pool keeps one idle region for a sequential successor.
    struct RunResultStorage {
        uint32_t pipeline_slot{UINT32_MAX};
        ReportedPool::Lease lease;
        DeviceRunResultRegion region{};
        RunRecordRead read{RunRecordRead::NotAttempted};
        int transfer_rc{0};
        bool initialized{false};
        bool retain_evidence{false};
        bool evidence_observed{false};
        // The run's own lease ends at finalize; each external retain adds one.
        // The pool region stays owned until both are gone.
        NativeInvocationEvidence::Snapshot observed_evidence{};
    };
    // Owned by the live call, independently of its reusable execution slot.
    std::unordered_map<uint64_t, RunResultStorage> run_result_storage_;
    mutable std::mutex run_result_mu_;
    // The boundary completion each run's own drain or poll observed, retained
    // because the drain's cleanup retires the fence that could otherwise be
    // asked. See host/run_evidence_retention.h.
    RunBoundaryLedger run_boundaries_observed_;
    // AICPU runtime registration and entry handles are ready.
    bool aicpu_runtime_registered_{false};
    // The control stream has completed simpler_aicpu_init.
    bool aicpu_initialized_{false};
    // Shared diagnostics collectors. Each subclass initializes its own
    // (a2a3 wraps `halHostRegister`/`Unregister` callbacks, a5 uses
    // direct `rtMalloc`/`rtFree`), but the storage and lifetime live
    // on the base. `DepGenCollector` is not shared — each arch that
    // implements dep_gen (a2a3, a5) keeps it on its own subclass.
    /**
     * This context's diagnostic credit progress, and what a blocked admission
     * waits on.
     *
     * Advanced by every path that frees an output slot or a terminal bank, so
     * a run declined for capacity has something to block on instead of a busy
     * loop. Reached from the extension only through the three C entries, which
     * carry integers and the opaque handle and nothing else.
     */
    simpler::dfx::credit::DiagnosticCreditSignal credit_signal_;

    /**
     * Whether the collectors' credit callbacks have been installed.
     *
     * One-shot. They are assigned before any collector thread starts and
     * never reassigned, so a background writer calling one never races the
     * assignment.
     */
    bool credit_notifiers_installed_{false};

    ChipSwimlaneCollector chip_swimlane_collector_;
    simpler::dfx::ExecutionCoordinator dfx_execution_;
    std::mutex dfx_execution_setup_mu_;
    void *dfx_execution_gm_{nullptr};
    // Not a collector: the state the runtime's bind writes into, read by
    // whichever per-event views the run enabled. Its two readers are gated
    // independently, so it belongs to neither. One per pipeline slot, because a
    // bind is preparation and a prepared successor prepares while its
    // predecessor still owns the collectors — see host_phase_run_state.h.
    RunResourceSlots<HostPhaseRunState> host_phase_runs_;
    // What each set committed when its run proved the slot, measured at the
    // one point the preparation's resources are all committed and before the
    // heap lease moves into the published resources.
    RunResourceSlots<RunResourceCost> run_resource_costs_;
    ArgsDumpCollector dump_collector_;
    PmuCollector pmu_collector_;
    // Reference-counted for the whole of PMU collection, which spans every
    // retained run: a predecessor's close must not stop a channel its
    // successor is still counting under.
    AicorePmuLease pmu_lease_;
    ScopeStatsCollector scope_stats_collector_;
    // The host-built graph's owner. Not a device collector: nothing it holds
    // is written by the device, and no run boundary reads it.
    simpler::dfx::host_graph::HostGraphExporter host_graph_exporter_;

    // Enablement for the four shared diagnostics sub-features.
    ChipSwimlaneLevel chip_swimlane_level_{ChipSwimlaneLevel::DISABLED};  // resolved from set_chip_swimlane_enabled()
    bool pmu_enabled_{false};                                             // resolved from set_pmu_enabled()
    std::string output_prefix_{};                                         // diagnostic artifact root directory
protected:
    // Test-visible snapshot of one epoch's result region. Production callers
    // reach the same state through the run-result API.
    struct ResultRegionSnapshot {
        bool found{false};
        void *device_ptr{nullptr};
        bool initialized{false};
        bool retain_evidence{false};
        bool evidence_observed{false};
        NativeInvocationEvidence::Snapshot observed_evidence{};
    };
    ResultRegionSnapshot result_region_snapshot(uint64_t run_epoch, uint32_t pipeline_slot) const;
    // The most recent evidence read, kept after its epoch is released so the
    // observation remains inspectable. Test-visible; production reads the log.
    const ResultRegionSnapshot &last_observed_result_region() const { return last_observed_result_region_; }
    void *idle_result_device_ptr() const { return reported_pool_.idle_device_ptr(); }
    bool idle_result_initialized() const { return reported_pool_.idle_region_initialized(); }
    void *pending_failed_result_device_ptr() const { return reported_pool_.pending_failed_device_ptr(); }
    // Called under run_result_mu_; records that this epoch's evidence tail is
    // worth reading even when the run is not a diagnostic recording.
    void set_result_retain_evidence(uint64_t run_epoch, uint32_t pipeline_slot);

private:
    int prepare_submission_slot_resources(uint32_t pipeline_slot);
    // Called under run_result_mu_; no-op when the epoch has no unread evidence.
    int read_result_evidence(RunResultStorage &storage);
    // Called under run_result_mu_; releases the pool region once every lease
    // has ended and the evidence has been read.
    int finish_result_release(RunResultStorage &storage);
    ResultRegionSnapshot last_observed_result_region_;
};
