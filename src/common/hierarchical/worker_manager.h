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
 * WorkerManager — worker pool lifecycle and dispatch.
 *
 * Owns one endpoint lane per registered worker.
 * Provides idle-worker selection and dispatch to the Scheduler.
 * The Scheduler drives both the DAG and endpoint progress through the Manager.
 *
 * SUB and NEXT_LEVEL ranks occupy separate worker-id namespaces.
 * The scheduler drives endpoint submission, staging and completion.
 */

#pragma once

#include <atomic>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "../task_interface/buffer.h"
#include "../task_interface/call_config.h"
#include "../worker/device_memory_info.h"
#include "../worker/runtime_c_api.h"
#include "remote_wire.h"
#include "types.h"

class Ring;  // forward decl — owns the slot state pool
class WorkerManager;
class PosixShmHolder;

enum class WorkerPreparationDisposition : int32_t {
    NONE = 0,
    VALIDATED_ONLY = 1,
    NATIVE_PREPARED = 2,
};

// A chip may return execution credit before an observer releases its run.
inline constexpr size_t MPI_RETAINED_RUN_RESERVE = 2;

uint64_t child_dfx_flush_budget_ms(double timeout_s);

struct DfxFlushReport {
    uint64_t session_id;
    uint64_t watermark_epoch;
    uint64_t published;
    uint64_t failed;
};

struct ControlResult {
    std::string worker_type;
    int32_t worker_id{0};
    bool ok{false};
    std::string error_message;
};

// =============================================================================
// WorkerDispatch — per-dispatch handle handed to a WorkerThread.
// =============================================================================
//
// `task_slot` is the slot id; `group_index` is 0 for single tasks and
// 0..group_size-1 for group members. The thread resolves callable / args /
// config by reading `ring->slot_state(task_slot)`.

struct WorkerDispatch {
    TaskSlot task_slot{INVALID_SLOT};
    int32_t group_index{0};
    uint64_t dispatch_id{0};
    bool prepare_only{false};
};

enum class WorkerProgressKind : int32_t {
    FRAME_STAGED = 0,
    ACCEPTED = 1,
    COMPLETED = 2,
    ENDED = 3,
};

struct WorkerEndpointProgress {
    WorkerProgressKind kind{WorkerProgressKind::FRAME_STAGED};
    WorkerDispatch dispatch{};
    WorkerCompletion completion{};
    WorkerPreparationDisposition preparation_disposition{WorkerPreparationDisposition::NONE};
};

enum class WorkerEndpointKind : int32_t {
    UNKNOWN = 0,
    REMOTE_L3 = 1,
    REMOTE_L2 = 3,
    REMOTE_SUB = 4,
};

struct WorkerEndpointCaps {
    WorkerEndpointKind kind{WorkerEndpointKind::UNKNOWN};
    int32_t worker_id{-1};
    bool remote{false};
    bool supports_task_dispatch{true};
    bool supports_control{true};
    uint32_t max_inflight_tasks{1};
    bool supports_frame_staging{false};
    std::string transport;
};

enum class MpiTaskPhase { Pending, Launched, Ended, Completed, Failed };

struct MpiTaskReceipt {
    uint64_t sequence{0};
    RunId parent_run{INVALID_RUN_ID};
    WorkerDispatch dispatch{};
    uint32_t slot{0};
    uint64_t generation{0};
    uint64_t leaf_dispatch{0};
    uint32_t capacity{0};
    bool accepted{false};
    MpiTaskPhase phase{MpiTaskPhase::Pending};
    WorkerPreparationDisposition preparation{WorkerPreparationDisposition::NONE};
    bool activation_sent{false};
    uint32_t group_size{0};
};

struct MpiChipSnapshot {
    uint32_t process_id{0};
    std::vector<MpiTaskReceipt> tasks;
};

class WorkerEndpoint {
public:
    virtual ~WorkerEndpoint() = default;

    virtual const WorkerEndpointCaps &caps() const = 0;
    virtual MpiChipSnapshot chip_snapshot() { throw std::logic_error("endpoint is not an MPI chip executor"); }

    // Every endpoint is progress-driven by the Scheduler without a blocking
    // call per frame. submit_progress publishes one complete frame;
    // poll_progress reports monotonic events; activate_progress is a sticky
    // FIFO-launch permission that may arrive before the child stages the frame.
    virtual void submit_progress(Ring *ring, const WorkerDispatch &dispatch);
    /**
     * How many more frames this endpoint can publish right now.
     *
     * Bounded request transport is a resource separate from run capacity, so a
     * grant wider than the transport makes saturation an ordinary state rather
     * than a corrupt admission. Reaching zero is backpressure: the caller must
     * not admit a publication it cannot complete, and the next poll frees what
     * the child has finished copying out.
     *
     * The count is what is free at the instant it is read, with nothing held
     * back. What keeps two gates in one round from both acting on the same last
     * frame is that all publication for all endpoints runs on one thread —
     * `Scheduler::dispatch_claimed` is the only caller of either publication
     * entry point — so a second gate in that round reads this after the first
     * has already marked its frame published. The only other party that touches
     * frame ownership is the child's acknowledgement, which can only free one.
     *
     * An endpoint whose transport is not bounded reports no limit.
     */
    virtual size_t available_request_transport();
    virtual bool poll_progress(WorkerEndpointProgress &progress);
    virtual bool activate_progress(RunId run_id);
    virtual void request_progress_stop() noexcept;
    virtual void request_observation(RunId) {}
    virtual void request_peer_cancel(RunId) {}
    virtual void progress_observations() {}
    void set_observation_demand(std::function<bool(RunId)> query) { observation_demand_ = std::move(query); }
    void set_activation_permission(std::function<bool(RunId)> query) { activation_permission_ = std::move(query); }
    // Called when the owning progress driver catches an endpoint exception.
    // Implementations must turn already-published work into terminal progress
    // only after their child/device resources are quiescent.
    virtual void report_progress_error(const std::string &reason);
    // The return value says whether `dispatch` was published and will therefore
    // produce terminal progress through poll_progress(). A false result leaves
    // the unpublished dispatch with the caller after endpoint quiescence.
    virtual bool report_submission_error(const WorkerDispatch &dispatch, const std::string &reason);

    virtual void shutdown_child() {}
    virtual uint64_t control_committed_device_memory();
    virtual DeviceMemoryInfo control_device_memory_info();
    /**
     * Publish every diagnostic run this child has closed, and report.
     *
     * The budget applies to the rank reply. The surrounding admission locks
     * follow their own lifetime.
     */
    virtual DfxFlushReport control_dfx_flush(double timeout_s);
    virtual void control_prepare(const uint8_t *digest);
    virtual void control_remote_prepare_register(
        remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind, const uint8_t *digest,
        const void *payload, size_t payload_size
    );
    virtual void control_remote_commit_register(
        remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind, const uint8_t *digest
    );
    virtual void control_remote_abort_register(
        remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind, const uint8_t *digest
    );
    virtual void control_remote_unregister(
        remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind, const uint8_t *digest
    );
    virtual RemoteBufferHandle control_remote_malloc(size_t size);
    virtual void control_remote_free(const RemoteBufferHandle &handle);
    virtual void
    control_remote_copy_to(const RemoteBufferHandle &handle, uint64_t offset, const void *src, size_t size);
    virtual void control_remote_copy_from(void *dst, const RemoteBufferHandle &handle, uint64_t offset, size_t size);
    virtual RemoteBufferExport control_remote_export(
        const RemoteBufferHandle &handle, uint64_t offset, uint64_t size, uint32_t access_flags,
        const std::string &transport_profile
    );
    virtual RemoteBufferHandle control_remote_import(
        int32_t importer_worker_id, const RemoteBufferExport &export_desc, uint32_t requested_access_flags
    );
    virtual void control_remote_release_import(const RemoteBufferHandle &handle);
    virtual std::vector<uint8_t>
    control_remote_resource(remote_l3::ControlName control_name, const std::vector<uint8_t> &command_bytes);

protected:
    // Immutable host callbacks; neither is called under endpoint/admission locks.
    std::function<bool(RunId)> observation_demand_;
    std::function<bool(RunId)> activation_permission_;
};

// WorkerThread — one Scheduler-driven endpoint lane.
// =============================================================================

class WorkerThread {
public:
    WorkerThread() = default;
    ~WorkerThread() = default;
    WorkerThread(const WorkerThread &) = delete;
    WorkerThread &operator=(const WorkerThread &) = delete;

    // Initialize the endpoint lane.
    //
    // `ring` is a borrowed pointer to the engine's slot-state pool —
    // the Scheduler thread reads callable/args/config from
    // `ring->slot_state(task_slot)` on each dispatch.
    // on_complete(completion) is called after each endpoint run.
    void start(
        Ring *ring, const std::function<void(WorkerCompletion)> &on_complete,
        const std::function<void(WorkerDispatch)> &on_accept, const std::function<void(WorkerDispatch)> &on_staged,
        std::unique_ptr<WorkerEndpoint> endpoint
    );
    /** No staging announcement: for a caller that cannot launch a staged run early. */
    void start(
        Ring *ring, const std::function<void(WorkerCompletion)> &on_complete,
        const std::function<void(WorkerDispatch)> &on_accept, std::unique_ptr<WorkerEndpoint> endpoint
    ) {
        start(ring, on_complete, on_accept, {}, std::move(endpoint));
    }

    // Submit a dispatch to the endpoint. Non-blocking.
    void dispatch(WorkerDispatch d);
    void dispatch_prepared(WorkerDispatch d);
    // Complete a slot the scheduler already claimed when publication fails.
    // No endpoint capacity was consumed, but the run-level acceptance waiter
    // still needs its conservative terminal fallback.
    void complete_unpublished(WorkerDispatch d, const std::string &error_message);
    bool has_staged_run(RunId run_id) const;
    bool activate_prepared(RunId run_id);

    /**
     * Authorize the staged run to launch its device work now, without moving it
     * out of the staged lane.
     *
     * Distinct from `activate_prepared`, which promotes a staged run into the
     * active lane and therefore requires that lane to be free. Here the
     * predecessor is still executing and still owns the active lane and its
     * identity; only the staged run's own activation is requested. Reports
     * whether this call is the one that requested it.
     */
    bool authorize_staged_launch(RunId run_id);
    void progress();

    // The active lane and staged-successor lane are intentionally distinct.
    // A staged successor must not make a second task from the active run
    // dispatchable on the same device.
    bool idle() const;
    /**
     * Whether an ordinary dispatch can be published right now.
     *
     * `idle()` alone answers only for the lane. A publication also needs a
     * request frame, and transport is bounded independently of the grant, so
     * this is the gate an admitter consults before claiming a task for the
     * ordinary lane — the same obligation `can_stage` carries for the staged
     * ones.
     */
    bool can_dispatch() const;
    bool can_stage() const;
    bool busy() const { return inflight_.load(std::memory_order_acquire) != 0; }
    void set_on_ended(std::function<void(WorkerCompletion)> callback) { on_ended_ = std::move(callback); }
    // A non-allocating, non-throwing query of persistent run demand. Called
    // after publication and outside admission_mu_, never on a timer.
    void set_observation_demand(std::function<bool(RunId)> query) {
        observation_demand_ = query;
        endpoint_->set_observation_demand(std::move(query));
    }
    void set_activation_permission(std::function<bool(RunId)> query) {
        endpoint_->set_activation_permission(std::move(query));
    }
    void request_observation(RunId run_id) { endpoint_->request_observation(run_id); }
    void request_peer_cancel(RunId run_id) { endpoint_->request_peer_cancel(run_id); }
    const WorkerEndpointCaps &caps() const;
    MpiChipSnapshot chip_snapshot() { return endpoint_->chip_snapshot(); }
    int32_t worker_id() const;

    void stop();

    // Send SHUTDOWN to this rank.
    // Does NOT waitpid — the Python facade owns the child PID.
    void shutdown_child();

    uint64_t control_committed_device_memory();
    DeviceMemoryInfo control_device_memory_info();
    DfxFlushReport control_dfx_flush(double timeout_s);
    // Pre-warm a chip child by triggering simpler_register_callable for the digest's
    // target-local slot using the prepare command.
    void control_prepare(const uint8_t *digest);

    void control_remote_prepare_register(
        remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind, const uint8_t *digest,
        const void *payload, size_t payload_size
    );
    void control_remote_commit_register(
        remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind, const uint8_t *digest
    );
    void control_remote_abort_register(
        remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind, const uint8_t *digest
    );
    void control_remote_unregister(
        remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind, const uint8_t *digest
    );
    RemoteBufferHandle control_remote_malloc(size_t size);
    void control_remote_free(const RemoteBufferHandle &handle);
    void control_remote_copy_to(const RemoteBufferHandle &handle, uint64_t offset, const void *src, size_t size);
    void control_remote_copy_from(void *dst, const RemoteBufferHandle &handle, uint64_t offset, size_t size);
    RemoteBufferExport control_remote_export(
        const RemoteBufferHandle &handle, uint64_t offset, uint64_t size, uint32_t access_flags,
        const std::string &transport_profile
    );
    RemoteBufferHandle control_remote_import(
        int32_t importer_worker_id, const RemoteBufferExport &export_desc, uint32_t requested_access_flags
    );
    void control_remote_release_import(const RemoteBufferHandle &handle);
    std::vector<uint8_t>
    control_remote_resource(remote_l3::ControlName control_name, const std::vector<uint8_t> &command_bytes);

private:
    enum class SubmitDispatchResult : uint8_t {
        SUBMITTED,
        STOPPING,
        CAPACITY_EXCEEDED,
        STAGED_IDENTITY_CHANGED,
        // Publication threw and the failure has already been delivered — by the
        // endpoint, which may own a partially published dispatch, or by this
        // worker's own terminal. Distinct from SUBMITTED on purpose: the two
        // were one value, and a caller that cannot tell them apart cannot tell
        // "the run is live" from "the run is already failed". Both mean the
        // caller reports nothing further, and neither means the lane is free.
        PUBLICATION_REPORTED,
    };

    enum class LaneKind : uint8_t {
        ACTIVE = 0,
        STAGED = 1,
    };

    struct LaneState {
        bool occupied{false};
        bool activation_requested{false};
        // The endpoint owns the sticky intent, including publication delayed
        // until staging. Promotion preserves this fact with the dispatch.
        bool activation_handed_off{false};
        RunId run_id{INVALID_RUN_ID};
        uint64_t dispatch_id{0};
        // What the child reported it did with the staged frame. Staging admits
        // both dispositions, and only a natively prepared one holds work that
        // can be ordered behind another run — a validated-only frame fell back
        // to depth one and has nothing to launch early. Recorded when the
        // staging event arrives, so the authorization can refuse rather than
        // spend an activation the child will decline.
        WorkerPreparationDisposition preparation_disposition{WorkerPreparationDisposition::NONE};
    };

    Ring *ring_{nullptr};
    std::unique_ptr<WorkerEndpoint> endpoint_;
    std::function<void(WorkerCompletion)> on_complete_;
    std::function<void(WorkerDispatch)> on_accept_;
    // A run's dispatch was staged at its child. Non-throwing by contract, like
    // the two above: it runs on the progress driver.
    std::function<void(WorkerDispatch)> on_staged_;
    // Nonterminal payload: task/group and measured endpoint capacity only.
    std::function<void(WorkerCompletion)> on_ended_;
    std::function<bool(RunId)> observation_demand_;
    std::vector<uint64_t> execution_ended_dispatch_ids_;
    std::atomic<bool> shutdown_{false};
    std::atomic<uint32_t> inflight_{0};
    std::atomic<uint32_t> execution_inflight_{0};
    uint64_t next_dispatch_id_{1};
    // Linearizes stop with endpoint publication and prepared activation.
    std::mutex admission_mu_;
    mutable std::mutex lane_mu_;
    // Index 0 is the active lane; the rest are staged lanes, one per run this
    // endpoint may hold beyond the active one. A staged lane is found by the
    // run and dispatch identity independently of its MPI message sequence.
    // Sized at `start` to the endpoint's capacity, which is the count of runs
    // its child may hold at once.
    std::vector<LaneState> lanes_;
    // Scratch for `progress`'s activation pass, sized beside `lanes_` so that
    // path allocates nothing. The progress thread is its only reader and writer.
    std::vector<RunId> activation_scratch_;
    std::unordered_set<uint64_t> accepted_dispatch_ids_;
    std::unordered_map<uint64_t, std::string> accept_errors_;

    SubmitDispatchResult submit_dispatch(WorkerDispatch d, size_t lane_index, RunId expected_run_id = INVALID_RUN_ID);
    static constexpr size_t kActiveLane = 0;
    static constexpr size_t kFirstStagedLane = 1;
    LaneState &lane(LaneKind kind) { return lanes_[static_cast<size_t>(kind)]; }
    const LaneState &lane(LaneKind kind) const { return lanes_[static_cast<size_t>(kind)]; }
    LaneState &lane_at(size_t index) { return lanes_[index]; }
    /** How many staged lanes this endpoint may use, bounded by what it admits at once. */
    size_t staged_lane_count() const {
        const uint32_t inflight_cap = caps().max_inflight_tasks;
        const size_t usable = inflight_cap > 1 ? static_cast<size_t>(inflight_cap) : 1;
        return (usable < lanes_.size() ? usable : lanes_.size()) - 1;
    }
    /** The staged lane holding `run_id`, or `lanes_.size()` when none does. */
    size_t staged_lane_of_locked(RunId run_id) const {
        for (size_t index = kFirstStagedLane; index < kFirstStagedLane + staged_lane_count(); ++index) {
            if (lanes_[index].occupied && lanes_[index].run_id == run_id) return index;
        }
        return lanes_.size();
    }
    /** The staged lane holding `dispatch_id`, or `lanes_.size()` when none does. */
    size_t staged_lane_for_dispatch_locked(uint64_t dispatch_id) const {
        for (size_t index = kFirstStagedLane; index < kFirstStagedLane + staged_lane_count(); ++index) {
            if (lanes_[index].occupied && lanes_[index].dispatch_id == dispatch_id) return index;
        }
        return lanes_.size();
    }
    /** A free staged lane, or `lanes_.size()` when every one is taken. */
    size_t free_staged_lane_locked() const {
        for (size_t index = kFirstStagedLane; index < kFirstStagedLane + staged_lane_count(); ++index) {
            if (!lanes_[index].occupied) return index;
        }
        return lanes_.size();
    }
    void release_lane(size_t lane_index, uint64_t dispatch_id);
    void release_lane_unconditional(size_t lane_index);
    void finish_progress_dispatch(const WorkerEndpointProgress &progress);
    void fail_submission(const WorkerDispatch &dispatch, const std::string &reason);
    void fail_progress_driver(const std::string &reason) noexcept;
};

// =============================================================================
// WorkerManager — worker pool lifecycle and dispatch
// =============================================================================

class WorkerManager {
public:
    using OnCompleteFn = std::function<void(WorkerCompletion)>;
    using OnAcceptFn = std::function<void(WorkerDispatch)>;
    using OnStagedFn = std::function<void(WorkerDispatch)>;

    void add_next_level_endpoint(std::unique_ptr<WorkerEndpoint> endpoint);
    void add_sub_endpoint(std::unique_ptr<WorkerEndpoint> endpoint);
    void control_sub(int32_t worker_id, remote_l3::ControlName control, const std::vector<uint8_t> &payload);

    // `on_complete` and `on_accept` are non-throwing contracts: the endpoint lane invokes
    // `on_complete` after endpoint ownership has ended, so no lower layer can
    // reconstruct run accounting if it unwinds. `on_accept` advances the run's
    // launch fence; pass an empty function only when nothing waits on that
    // fence, since an omitted callback leaves pending_accepts non-zero forever.
    // No default: the choice is the caller's.
    // `on_staged` is optional: it announces that a child holds a prepared
    // frame, which only a caller that can launch a staged run early has any use
    // for. Non-throwing on the same terms as the other two.
    // `on_ended` carries task/group and measured endpoint capacity without
    // transferring the entry or delivering the semantic result.
    void start(
        Ring *ring, const OnCompleteFn &on_complete, const OnAcceptFn &on_accept, const OnStagedFn &on_staged = {},
        const OnCompleteFn &on_ended = {}, const std::function<bool(RunId)> &observation_demand = {},
        const std::function<bool(RunId)> &activation_permission = {}
    );
    void stop_workers();
    void stop();
    void progress();
    void request_observation(RunId run_id);
    void request_peer_cancel(RunId run_id);

    WorkerThread *get_worker_by_id(WorkerType type, int32_t worker_id) const;
    std::vector<int32_t> next_level_worker_ids() const;

    // SUB has no worker-selection API. Pick any idle SUB worker not already
    // selected for the same group dispatch.
    WorkerThread *pick_idle_sub_excluding(const std::vector<WorkerThread *> &exclude) const;

    bool any_busy() const;
    bool has_staged_run(RunId run_id) const;
    bool activate_prepared_run(RunId run_id);
    /** @see WorkerThread::authorize_staged_launch. */
    bool authorize_staged_launch(RunId run_id);

    // Forward callable preparation to a specific NEXT_LEVEL worker. Thin wrapper
    // over WorkerThread::control_prepare; exposed at manager level so the
    // Python facade can prewarm without reaching into individual endpoint lanes.
    void control_prepare(int worker_id, const uint8_t *digest);

    ControlResult control_remote_prepare_register(
        int worker_id, remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind, const void *payload,
        size_t payload_size, const uint8_t *digest
    );
    ControlResult control_remote_commit_register(
        int worker_id, remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind,
        const uint8_t *digest
    );
    ControlResult control_remote_abort_register(
        int worker_id, remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind,
        const uint8_t *digest
    );
    ControlResult control_remote_unregister(
        int worker_id, remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind,
        const uint8_t *digest
    );
    RemoteBufferHandle control_remote_malloc(int worker_id, size_t size);
    void control_remote_free(const RemoteBufferHandle &handle);
    void control_remote_copy_to(const RemoteBufferHandle &handle, uint64_t offset, const void *src, size_t size);
    void control_remote_copy_from(void *dst, const RemoteBufferHandle &handle, uint64_t offset, size_t size);
    RemoteBufferExport control_remote_export(
        const RemoteBufferHandle &handle, uint64_t offset, uint64_t size, uint32_t access_flags,
        const std::string &transport_profile
    );
    RemoteBufferHandle control_remote_import(
        int32_t importer_worker_id, const RemoteBufferExport &export_desc, uint32_t requested_access_flags
    );
    void control_remote_release_import(const RemoteBufferHandle &handle);
    std::vector<uint8_t> control_remote_resource(
        int worker_id, remote_l3::ControlName control_name, const std::vector<uint8_t> &command_bytes
    );

private:
    std::vector<std::unique_ptr<WorkerEndpoint>> next_level_endpoint_entries_;
    std::vector<std::unique_ptr<WorkerEndpoint>> sub_endpoint_entries_;

    std::vector<std::unique_ptr<WorkerThread>> next_level_threads_;
    std::vector<std::unique_ptr<WorkerThread>> sub_threads_;
};
