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
 * Orchestrator — DAG builder.
 *
 * Public API (called by the user's orch fn during Worker::run):
 *   - submit_next_level(CallableIdentity, TaskArgs, CallConfig, worker_id)
 *   - submit_next_level_group(CallableIdentity, vector<TaskArgs>, CallConfig, worker_ids)
 *   - submit_sub(CallableIdentity, TaskArgs)
 *   - submit_sub_group(CallableIdentity, vector<TaskArgs>)
 *   - alloc(shape, dtype, identity) — runtime-owned intermediate buffer (returns its VA)
 *
 * The builder validates payloads and resolves producer ids. The Scheduler
 * runs the queued registration, scope release and retirement operations.
 */

#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../task_interface/call_config.h"
#include "../task_interface/callable.h"
#include "../task_interface/data_type.h"
#include "../task_interface/group_task_args.h"
#include "../task_interface/tensor.h"
#include "../worker/run_resource_arena.h"
#include "../worker/device_memory_info.h"
#include "worker_manager.h"
#include "ring.h"
#include "scope.h"
#include "tensormap.h"
#include "types.h"

class WorkerManager;
class Scheduler;

// Borrowed only for synchronous graph construction. A task owns its packed
// bytes in the worker's H2D mapping or the scheduler-managed Host heap.
struct ProgramHostInputs {
    std::function<CanonicalIdentity(int32_t)> heap_identity;
    std::function<void(const Tensor &, void *, size_t)> copy;
};

// Standalone snapshots collect both kinds of evidence because their Run is not known.
struct GroupRequirements {
    bool reads{true};
    bool envelope{true};
};

// Admission covers every backing, including operands without DAG edges.
struct GroupAccess {
    TensorMap::Accesses dependencies;
    BufferIndex<RunState::TensorResource> resources;
    bool complete{true};
    bool reads_collected{true};

    void add(const Tensor &view, TensorArgType tag, int32_t target, bool no_dep = false);
};

class LocalGroupTemplate {
public:
    static std::optional<LocalGroupTemplate> prepare(
        const GroupTaskArgs &source, const std::vector<int32_t> &workers, const GroupTaskArgs::Contexts &contexts,
        const std::string &token, const ChipCallable *chip = nullptr
    );

    const GroupTaskArgs &snapshot() const { return *plan; }
    const std::vector<int32_t> &targets() const { return workers; }

private:
    friend class Orchestrator;
    friend struct GroupTaskArgsBuilder;

    using BufferVisitor = std::function<void(size_t, size_t, int32_t, const BufferDescriptor &)>;
    static std::optional<LocalGroupTemplate> prepare_snapshot(
        std::shared_ptr<const GroupTaskArgs> plan, std::vector<int32_t> workers, GroupTaskArgs::Contexts contexts,
        std::string token, const ChipCallable *chip, const BufferVisitor &visit_buffer, GroupRequirements needs = {}
    );

    LocalGroupTemplate(
        std::shared_ptr<const GroupTaskArgs> snapshot, std::vector<int32_t> targets, GroupTaskArgs::Contexts rows,
        std::string token, size_t bytes
    ) :
        plan(std::move(snapshot)),
        workers(std::move(targets)),
        contexts(std::move(rows)),
        shm_token(std::move(token)),
        wire_bytes(bytes) {}

    std::shared_ptr<const GroupTaskArgs> plan;
    std::vector<int32_t> workers;
    GroupTaskArgs::Contexts contexts;
    std::string shm_token;
    size_t wire_bytes;
    size_t descriptors{};
    int64_t check_start{};
    int64_t check_ns{};
    GroupAccess access;
};

// ---------------------------------------------------------------------------
// TaskHandle — run-scoped producer handle
// ---------------------------------------------------------------------------
//
// Downstream consumers reference outputs by their own tensor pointers (the
// tensors live in the HeapRing allocated by the Worker), and tensormap.lookup
// finds the producer slot from the data pointer. No outputs[] field needed.
// The Python facade exposes this as an opaque handle for TaskArgs.add_dep()
// and TaskArgs.add_dep_wait().

using SubmitResult = TaskHandle;

// Deterministic seams for exception-safety and concurrency tests. Production workers
// leave the callback unset.
enum class OrchestratorTestPoint : int32_t {
    SCOPE_REGISTERED = 0,
    PRODUCER_FORWARD_EDGE_PUBLISHED = 1,
    FAILURE_FANIN_SNAPSHOT = 2,
    GROUP_MEMBER_STATES_PREPARED = 3,
    ALLOC_RUN_SLOT_REGISTERING = 4,
    ALLOC_OUTPUT_KEY_PREPARED = 5,
    SUBMIT_RUN_SLOT_REGISTERING = 6,
    SUBMIT_OUTPUT_KEY_PREPARED = 7,
    BEGIN_RUN_MAP_PUBLISHED = 8,
    BEGIN_RUN_FIFO_PUBLISHED = 9,
    RUN_CLOSE_BUILDER_RELEASED = 10,
    RUN_CLOSE_PHASE_OBSERVED = 11,
    RUN_ACTIVATION_LEASE_ACQUIRED = 12,
    RUN_ACTIVATION_PUBLISHED = 13,
    BEFORE_COMPACTION = 14,
    BEFORE_SCOPE_RELEASE_POST = 15,
    BEFORE_ALLOC_COMPLETION_POST = 16,
    BEFORE_RUN_CLOSE_POST = 17,
    RUN_WAIT_POLL = 18,
    RUN_WAIT_BLOCK = 19,
    BEFORE_RUN_RETIRE_POST = 20,
};

// ---------------------------------------------------------------------------
// Orchestrator
// ---------------------------------------------------------------------------

class ParentCancelCleanupFailed : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class Orchestrator {
public:
    explicit Orchestrator(int32_t level = 3) :
        level_(level) {}

    void init(
        TensorMap *tensormap, Ring *allocator, Scope *scope, ReadyQueue *ready_sub_queue,
        NextLevelReadyQueues *ready_next_level_queues, WorkerManager *manager = nullptr,
        std::function<void()> ready_notify_cb = {}, DirectedSubReadyQueues *targeted_sub_queues = nullptr
    );

    // Allocate an intermediate buffer from the Worker's HeapRing (MAP_SHARED, visible to forked child
    // workers) and return its VA. Registered in the tensormap under its canonical identity
    // (matching how infer_deps keys a Tensor), so the caller can wrap the VA as a FORK_SHM
    // Buffer carrying `identity` and a ref over it dependency-wires to this slot. Backs
    // Worker.alloc_shared_tensor / Orchestrator.alloc (Python).
    //
    // Lifetime: aligned with a synthetic task slot. The buffer is reclaimed (FIFO, via last_alive) once
    // every downstream consumer tagging the ref has reached CONSUMED and scope_end has released the
    // scope ref.
    uint64_t alloc(const std::vector<uint32_t> &shape, DataType dtype, const CanonicalIdentity &identity);

    BufferDescriptor
    describe_shared_buffer(uint64_t address, uint64_t nbytes, const CanonicalIdentity &identity) const {
        return allocator_->shared_descriptor(address, nbytes, identity);
    }

    // Bytes currently committed by a specific next-level worker's device
    // allocator. Thread-safe: can be called from the orch thread while the
    // target worker is running a task (MemoryAllocator is mutex-protected).
    uint64_t committed_device_memory(int worker_id);
    DeviceMemoryInfo device_memory_info(int worker_id);

    /**
     * Publish every diagnostic run a next-level worker has closed.
     *
     * Serialized against the other control commands by that endpoint's mailbox
     * mutex, like every command here. The caller is responsible for issuing it
     * only when no run of its own is outstanding.
     */
    DfxFlushReport flush_diagnostics(int worker_id, double timeout_s);

    // Submit a NEXT_LEVEL task. `callable` is the stable identity returned
    // by Worker.register(); the child resolves its digest to a private slot.
    // Tags inside `args` drive dependency inference; OUTPUT tensors with
    // null data are auto-allocated from the HeapRing.
    // `worker_id`: exact stable NEXT_LEVEL worker id that runs this task.
    SubmitResult submit_next_level(
        const CallableIdentity &callable, const TaskArgs &args, const CallConfig &config, int32_t worker_id,
        const std::vector<int32_t> &eligible_worker_ids = {}, const RemoteTaskArgsSidecar &remote_sidecar = {},
        std::shared_ptr<TaskCompletion> completion = {}, const ProgramHostInputs &host = {}
    );

    GroupRequirements group_requirements() const;

    // Both forms submit one DAG node. Explicit arguments use worker_ids in
    // member order. A local template already owns its ordered targets.
    SubmitResult submit_next_level_group(
        const CallableIdentity &callable, std::vector<TaskArgs> args_list, const CallConfig &config,
        const std::vector<int32_t> &worker_ids, const std::vector<std::vector<int32_t>> &eligible_worker_ids = {},
        const std::vector<RemoteTaskArgsSidecar> &remote_sidecars = {}, std::shared_ptr<TaskCompletion> completion = {},
        const ProgramHostInputs &host = {}
    );

    SubmitResult submit_next_level_group(
        const CallableIdentity &callable, const LocalGroupTemplate &group, const CallConfig &config,
        const std::vector<std::vector<int32_t>> &eligible_worker_ids, std::shared_ptr<TaskCompletion> completion = {},
        const ProgramHostInputs &host = {}
    );

    // Python calls this before pinning. Native admission repeats it with the pinned views.
    void plan_sub_hosts(
        const std::vector<TaskArgs> &members, std::optional<int32_t> worker_id,
        std::vector<RemoteTaskArgsSidecar> &sidecars
    ) const;

    SubmitResult submit_sub(
        const CallableIdentity &callable, const TaskArgs &args, std::optional<int32_t> worker_id = std::nullopt,
        std::shared_ptr<TaskCompletion> completion = {}, std::vector<RemoteTaskArgsSidecar> sidecars = {}
    );

    SubmitResult submit_sub_group(
        const CallableIdentity &callable, const std::vector<TaskArgs> &args_list,
        std::vector<RemoteTaskArgsSidecar> sidecars = {}
    );

    // Only the calling orchestration thread builds a run at a time. INVALID_RUN_ID
    // asks the caller to resolve the full FIFO's held head and retry admission.
    RunId begin_run(
        bool hold_activation = false, bool enqueue_before_success = false,
        std::shared_ptr<CompletionCallbackThread> predecessor_callback = nullptr
    );
    // A submitter can hold the root task through finalization and observe it
    // directly. A null result means the FIFO head needs external progress.
    std::shared_ptr<RunState> begin_root_task(
        bool hold_activation, bool enqueue_before_success,
        std::shared_ptr<CompletionCallbackThread> predecessor_callback
    );
    // Resolve an explicitly requested predecessor-success dependency. Failure
    // cancels staged descriptors before their native launch or output delivery.
    void resolve_held_run(RunId run_id, bool success);
    RunId wait_any_run(const std::vector<RunId> &run_ids, double timeout_seconds);
    void wake_wait_any();
    void cancel_wait_any();
    // Multi-rank windows require whole-parent execution order. Preparation is
    // independent of this fence; only confirmed physical release removes it.
    // Enable at the FIFO head before submitting its first task. An execution
    // authorization already published to a child cannot be revoked here.
    void set_comm_execution_fence(uint64_t allocation_id, bool enabled);
    // Caller promises every opaque communication access belongs to these whole
    // domains. Actual Tensor arguments are collected independently by submit.
    // runtime_resources_retained only proves runtime lifetime safety; it does
    // not prove cross-run data independence. Seal after scope_end and before close.
    // A retained MPI domain must match the context bound on every target L2.
    void seal_run_resources(
        RunId run_id, const std::vector<uint64_t> &domain_allocation_ids, bool complete = false,
        bool runtime_resources_retained = false,
        std::optional<RunState::DomainIdentity> retained_mpi_domain = std::nullopt
    );

    /**
     * Size the lease pool before admission using the endpoints' common grant.
     * The FIFO tracks this capacity until endpoint reports refine it.
     */
    void configure_pipeline_depth(uint32_t granted_sets);

    /**
     * Narrow or widen what future admissions may take, from what the workers
     * have proved they can hold.
     *
     * Unlike `configure_pipeline_depth` this is legal at any time and changes
     * no table: the lease pool is already sized to the grant, and this only
     * moves the prefix of it `try_acquire` scans. So a decrease confines the
     * next acquisition and nothing else — a lease already granted stays valid,
     * its run keeps its slot, and admission simply waits until the queue drains
     * below the new figure. No record, result or output is dropped.
     *
     * Clamped into `[1, grant]`: a context always holds the run it is
     * executing, and it can never hold more sets than it was granted.
     *
     * @param sets what the workers jointly report they can hold
     */
    void update_admissible_depth(uint32_t sets);

    /** What future admissions may currently take. */
    uint32_t admissible_depth() const;
    uint32_t nested_depth(RunId id) const;

    /**
     * Record what one endpoint reports it can hold.
     *
     * Reports are folded at execution retirement so a single early report
     * cannot widen admission ahead of a tighter endpoint. Final results can
     * update the capacity again after physical END.
     *
     * Zero is "no report" and changes nothing.
     */
    void note_endpoint_capacity(int32_t worker_id, uint32_t sets);
    void note_endpoint_failure(RunId run_id, const MailboxEndpointIdentity &identity, const std::string &message) {
        const auto run = find_run(run_id);
        if (run == nullptr) return;
        std::lock_guard<std::mutex> lk(run->completion_mu);
        run->endpoint_failures.push_back({identity, message});
    }

    std::vector<RunState::EndpointFailure> take_endpoint_failures(RunId run_id) {
        const auto run = find_run(run_id);
        if (run == nullptr) return {};
        std::lock_guard<std::mutex> lk(run->completion_mu);
        return std::exchange(run->endpoint_failures, {});
    }

    void note_l2_draining(RunId run_id);
    void close_run_submission(RunId run_id);
    void fail_run_submission(RunId run_id, std::exception_ptr error = nullptr);
    void request_parent_cancel(RunId run_id);
    void abandon_parent_cancel(RunId run_id);
    // Caller holds the scheduler loop lock. Wake waiters without releasing leases.
    void abandon_from_progress(RunId run_id, std::exception_ptr cause);
    void wait_root_accepted(RunState &run);
    void wait_root(RunState &run);
    bool wait_root_for(RunState &run, double timeout_seconds);
    bool root_done(RunState &run) const;
    void wait_run_accepted(RunId run_id);
    bool run_accepted(RunId run_id) const;
    void wait_run(RunId run_id);
    bool wait_run_for(RunId run_id, double timeout_seconds);
    bool run_done(RunId run_id) const;
    bool run_cancel_cleanup_failed(RunId run_id) const;
    bool run_l2_draining(RunId run_id) const;
    // Non-allocating query after endpoint publication, outside admission locks.
    bool run_observation_requested(RunId run_id) const noexcept;
    bool run_failed(RunId run_id) const;
    bool can_dispatch_run(RunId run_id) const;

    /**
     * The run the scheduler may dispatch from, or INVALID_RUN_ID when none is.
     *
     * Stricter than `active_run_id()`: the FIFO head must also be EXECUTING and
     * still own its pipeline lease, so a head whose lease was released cannot
     * have further work handed down under it.
     */
    RunId dispatchable_run_id() const;

    // Only an L4 dispatcher can activate independent L3 requests.
    std::vector<RunId> activate_independent_subtrees(RunId head);

    /**
     * Block until `run_id` holds the whole-run FIFO head, or is terminal.
     *
     * Direct device control bypasses the ready-queue FIFO, so a caller acting
     * on behalf of a run must wait here before touching a child. The run is
     * explicit: only the thread actually inside that run's graph callback may
     * be ordered against it. A success hold on this run or an earlier FIFO
     * entry rejects control with std::logic_error. Resolving the hold can
     * require the submitting thread outside its graph callback.
     * INVALID_RUN_ID returns immediately.
     */
    void await_run_admission(RunId run_id);
    RunId active_run_id() const;

    // All consecutive, leased PREPARED runs behind the active head.
    std::vector<RunId> preparable_run_ids() const;
    // Only the FIFO head has proof that no earlier dispatch can still arrive.
    RunId preparation_ordered_run_id() const;
    std::vector<RunId> held_enqueue_run_ids() const;

    // Scheduler-only: staging must follow every earlier run's publication on
    // this endpoint, including its dependency-blocked singles and groups.
    // The scheduler loop mutex keeps RUNNING claims and publication indivisible.
    bool can_stage_child_run(RunId run_id, int32_t worker_id) const;
    bool can_stage_run_on_worker(RunId run_id, int32_t worker_id) const;

    // Preparable successors whose predecessors have all closed submission
    // and had every dispatch accepted without error, in FIFO order.
    std::vector<RunId> early_launch_run_ids() const;
    // Current normal or early activation permission, from one policy snapshot.
    // Used outside endpoint/admission locks when handing over observation demand.
    bool run_activation_authorized(RunId run_id) const noexcept;

    /**
     * A run's dispatch reached a child and was staged there.
     *
     * The reverse order of the early-launch predicate's two halves: the active
     * head may already have had every dispatch accepted when the successor's
     * frame is staged, and nothing else announces that. Non-throwing by
     * contract — it is reached from the worker progress driver.
     */
    void notify_run_staged(RunId run_id);
    void release_run(RunId run_id);
    // Called after the Scheduler has drained its last retirement command.
    void check_retirement_error() const;

    // Open a nested scope. Every task submitted between this call and the
    // matching `scope_end()` picks a heap ring based on the current scope
    // depth (`min(depth, MAX_RING_DEPTH - 1)`) so its slab reclaims
    // independently of the outer scope's slabs (Strict-1). `Worker::run`
    // opens the outermost scope automatically; user orch fns may nest up
    // to `MAX_SCOPE_DEPTH` additional scopes.
    //
    // scope_end transfers all reference releases to the Scheduler without
    // waiting for completion. The run fence covers the queued releases.
    void scope_begin();
    void scope_end();

    void set_scheduler(Scheduler *scheduler) { scheduler_ = scheduler; }

    // Attach a scheduler/endpoint failure to the task's originating run.
    void report_task_error(TaskSlot slot, const std::string &message);

    // Called once for each dispatched group member after its endpoint has
    // accepted the launch, or conservatively at endpoint completion.
    void mark_task_accepted(TaskSlot slot);
    void mark_task_ended(TaskSlot slot, int32_t group_index = -1);

    // CONSUMED returns heap space. A failed writer can still supply an
    // implicit dependency while the builder is accepting tasks.
    bool on_consumed(TaskSlot slot);

    // Route a slot whose state is already READY to the queue that owns it.
    // Scheduler uses the same path after releasing the final dependency.
    void enqueue_ready(TaskSlot slot);

    GroupTemplatePool &group_pool() { return group_pool_; }

    // Initialization only. The parent and forked chip worker share this mapping.
    void set_program_input_pool(int32_t worker_id, uint64_t address, size_t bytes, const CanonicalIdentity &identity);

    void set_test_hook(std::function<void(OrchestratorTestPoint)> hook) { test_hook_ = std::move(hook); }

    // Deterministic observation seam for tests that must issue another submit
    // only after an asynchronous task failure has reached the current run.
    bool current_building_run_failed_for_test() const;
    size_t begin_run_waiter_count_for_test() const;

private:
    bool apply_admissible_depth_locked(uint32_t sets);

    const int32_t level_;
    GroupTemplatePool group_pool_;
    struct ProgramInputPool {
        BufferDescriptor descriptor{};
        uint8_t *base{};
        std::vector<std::shared_ptr<ProgramInputRange>> active;
        ProgramInputLease reserve(size_t bytes);
    };
    std::unordered_map<int32_t, ProgramInputPool> input_pools_;
    TensorMap *tensormap_ = nullptr;
    Ring *allocator_ = nullptr;
    Scope *scope_ = nullptr;
    WorkerManager *manager_ = nullptr;
    std::function<void()> ready_notify_cb_;
    std::function<void(OrchestratorTestPoint)> test_hook_;
    ReadyQueue *ready_sub_queue_ = nullptr;
    DirectedSubReadyQueues *targeted_sub_queues_ = nullptr;
    NextLevelReadyQueues *ready_next_level_queues_ = nullptr;

    mutable std::mutex runs_mu_;
    std::exception_ptr retirement_error_;  // First failed retirement. Protected by runs_mu_.
    bool cancel_cleanup_failed_ = false;   // Protected by runs_mu_. Only whole-worker teardown can recover.
    std::condition_variable runs_cv_;
    bool completion_wait_wake_{false};
    bool completion_wait_cancelled_{false};
    std::unordered_map<RunId, std::shared_ptr<RunState>> runs_;
    std::deque<RunId> run_fifo_;
    RunResourceArena run_resources_{kDefaultRunResourceSets};
    // Bounds both unretired FIFO entries and new leases. A shrink leaves
    // existing leases valid until retirement.
    uint32_t admission_depth_{kDefaultRunResourceSets};
    // What each endpoint last reported it can hold, by worker id. Folded by
    // `min` at whole-run retirement: one lease names a slot on every endpoint,
    // so the tightest endpoint is what the context can actually admit. An
    // endpoint without a report is absent from the fold. The arena grant
    // bounds the resulting admission depth.
    std::unordered_map<int32_t, uint32_t> endpoint_capacity_;
    // Even an identical report can supersede a direct admission depth update.
    bool endpoint_capacity_pending_{false};
    // Only for detecting newly authorized successors and waking the scheduler.
    RunId last_authorized_successor_{INVALID_RUN_ID};
    RunId last_held_enqueue_{INVALID_RUN_ID};
    std::unordered_set<uint64_t> comm_execution_fences_;
    RunId next_run_id_{1};
    RunId building_run_id_{INVALID_RUN_ID};
    RunId active_run_id_{INVALID_RUN_ID};
    size_t begin_run_waiters_{0};

    Scheduler *scheduler_{nullptr};
    bool off_scheduler() const;
    void reclaim_consumed(RunState &run);

    // Returns nullptr for an unknown id. Bookkeeping reached from the
    // scheduler and worker threads uses this instead of `get_run` — an
    // exception escaping those threads terminates the process.
    std::shared_ptr<RunState> find_run(RunId run_id) const;
    std::shared_ptr<RunState> get_run(RunId run_id) const;
    std::shared_ptr<RunState> current_building_run() const;
    void finalize_resources(RunState &run);
    void finish_submission(const std::shared_ptr<RunState> &run);
    void finish_run_if_ready(const std::shared_ptr<RunState> &run);
    static bool is_terminal(RunPhase phase);
    // Caller holds the run's completion_mu.
    void close_registration_locked(RunState &run);
    static bool acceptance_ready(const RunState &run);
    // Callers hold runs_mu_.
    bool quiescent_locked() const;
    bool dispatchable_locked(RunId run_id) const;

    /**
     * Give `run` a native pipeline-slot lease if it does not already hold one,
     * reporting whether it holds one on return. `*assigned` is set only when
     * this call is the one that acquired it.
     *
     * Non-blocking: a depleted pool leaves the run lease-less and the caller
     * unblocked. Blocking here would deadlock, because this runs under
     * `runs_mu_` and that is the mutex a retiring run needs to return the very
     * slot this call would wait for.
     */
    bool acquire_lease_locked(const std::shared_ptr<RunState> &run, bool *assigned = nullptr);
    /** The tightest endpoint report, or 0 when no endpoint has reported. */
    uint32_t folded_endpoint_capacity_locked() const;

    // Lease the head and consecutive closed successors in FIFO order.
    // New leases need a scheduler wake.
    bool refresh_leases_locked();

    /**
     * Whether every dispatch this run will ever issue has reached an endpoint
     * outcome, so no further dispatch of it can be issued.
     *
     * One decrement of the acceptance count certifies that *that* dispatch
     * reached an outcome — an ACCEPTED progress, or a terminal that never saw
     * one — and not that it succeeded, which is the property a successor needs.
     * The Scheduler accounts for each registration before the FIFO close
     * command publishes submission_closed. Returning to the caller after
     * posting that command does not establish acceptance.
     *
     * Takes the run's `completion_mu` under `runs_mu_`, the order
     * `acquire_lease_locked` already establishes.
     */
    static bool all_dispatches_accepted(const std::shared_ptr<RunState> &run);

    /**
     * Recompute the ordinary and held launch grants and report whether they added
     * a run. The caller owes the scheduler a wake on true, outside `runs_mu_`.
     *
     * Called at every transition that can change the answer: the last
     * acceptance arriving, submission closing, a lease refresh at retirement,
     * and a head becoming active. A staged run whose predecessor was already
     * fully accepted is the reverse order, and reaches this through the
     * endpoint's staging event.
     */
    bool refresh_early_launch_locked();
    bool preparable_locked(const RunState &run) const;
    // Number of consecutive runs eligible for activation, including the
    // active head. Both the scheduler and observation path hold runs_mu_.
    size_t launchable_prefix_size_locked() const;
    struct Inputs;
    void collect_run_resources(
        const std::shared_ptr<RunState> &run, WorkerType worker_type, const CallableIdentity &callable,
        const Inputs &inputs, const std::vector<int32_t> &worker_ids,
        const std::vector<RemoteTaskArgsSidecar> &remote_sidecars
    );
    bool comm_allows_early_launch_locked(const RunState &successor, size_t index) const;
    RunId held_enqueue_prefix_locked(std::vector<RunId> *grants) const;
    void activate_fifo_head();
    void retire_terminal_run(const std::shared_ptr<RunState> &run, std::unique_lock<std::mutex> registry);
    void retire_execution_if_ready(const std::shared_ptr<RunState> &run);
    void request_run_observation(RunState &run);
    bool wait_root_since(RunState &run, std::chrono::steady_clock::time_point start, double timeout_seconds);
    void cancel_run(RunId run_id, const std::string &message);
    void cancel_unstarted_run(const std::shared_ptr<RunState> &run, const std::string &message);
    void register_run_slot(const std::shared_ptr<RunState> &run, TaskSlot slot, size_t members = 1);
    void clear_run_ready_queues(RunId run_id);
    void compact_if_quiescent();
    void decrement_run_tasks(RunId run_id);
    void decrement_run_accepts(RunId run_id);
    static void record_run_error(const std::shared_ptr<RunState> &run, std::exception_ptr error);
    void record_run_error(RunId run_id, std::exception_ptr error);

    // Slot state lives in the Ring; the pointer stays stable for the
    // slot's lifetime. Throws if the id is out of range — callers that
    // hold a recently-allocated slot id should always get a valid pointer.
    TaskSlotState &slot_state(TaskSlot s);

    // The dispatch descriptors are private copies of the submitted views.
    SubmitResult submit_impl(
        WorkerType worker_type, const CallableIdentity &callable, const CallConfig &config,
        std::vector<TaskArgs> args_list, std::vector<int32_t> target_worker_ids = {},
        std::vector<std::vector<int32_t>> eligible_worker_ids = {},
        std::vector<RemoteTaskArgsSidecar> remote_sidecars = {}, std::shared_ptr<TaskCompletion> completion = {},
        const LocalGroupTemplate *group_template = nullptr, const ProgramHostInputs &host = {}
    );
    SubmitResult build_task_slot(
        const std::shared_ptr<RunState> &run, WorkerType worker_type, const CallableIdentity &callable,
        const CallConfig &config, std::vector<TaskArgs> args_list, std::vector<int32_t> target_worker_ids,
        std::vector<RemoteTaskArgsSidecar> remote_sidecars, const std::shared_ptr<TaskCompletion> &completion,
        const LocalGroupTemplate *group_template, const ProgramHostInputs &host,
        const std::vector<std::vector<int32_t>> &eligible_worker_ids
    );

    // Size, in aligned bytes, an OUTPUT tensor should occupy in the HeapRing.
    static uint64_t output_alloc_bytes(const ChipTensor &t);

    struct HostSnapshot;
    HostSnapshot plan_host_snapshot(const Inputs &inputs, const std::vector<int32_t> *local_targets);

    bool assign_group_lease(RunState &run, TaskSlotState &next, const TaskSlotState &prev, bool device_edge);

    struct ProducerDependency {
        TaskSlot slot{INVALID_SLOT};
        bool retain{false};
        bool device_only{false};
    };

    void register_dependencies(
        const std::shared_ptr<RunState> &run, TaskSlot slot, const std::vector<ProducerDependency> &producers
    );

    // Walk the tags of each TaskArgs in `args_list`, accumulating producer
    // edges (explicit wait/retain deps plus retained INPUT/INOUT deps) and
    // registering outputs in the tensormap (for
    // OUTPUT/INOUT/OUTPUT_EXISTING tags). Manually ordered arguments are skipped.
    // `target_worker_ids` maps NEXT_LEVEL args_list[i] to its exact worker for
    // TensorKey construction. It is empty for SUB tasks.
    void infer_deps(
        TaskSlot slot, const Inputs &inputs, const std::vector<int32_t> &target_worker_ids,
        const std::vector<RemoteTaskArgsSidecar> &remote_sidecars, std::vector<ProducerDependency> &producers,
        std::vector<TensorKey> &output_keys
    );
    void validate_explicit_deps(const RunState &run, const std::vector<TaskArgs> &args_list) const;
    void validate_worker_eligibility(
        WorkerType worker_type, const CallableIdentity &callable, const std::vector<TaskArgs> &args_list,
        const std::vector<int32_t> &target_worker_ids, const std::vector<std::vector<int32_t>> &eligible_worker_ids,
        const LocalGroupTemplate *group_template
    ) const;
    void validate_remote_sidecars(
        const std::vector<TaskArgs> &args_list, std::vector<RemoteTaskArgsSidecar> &remote_sidecars,
        const std::vector<int32_t> &target_worker_ids, const std::vector<std::vector<int32_t>> &eligible_worker_ids,
        const std::vector<std::vector<uint64_t>> &snapshot_offsets = {}
    ) const;

    // Release one fanout reference on 'slot'.
    // If all references are released → transition to CONSUMED.
    void release_ref(TaskSlot slot);
    void try_consume(TaskSlot slot);
};
