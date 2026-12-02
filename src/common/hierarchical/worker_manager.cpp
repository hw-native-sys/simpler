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

#include "worker_manager.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "common/host_span_names.h"
#include "common/host_span_scope.h"
#include "ring.h"

namespace {

std::string strip_control_prefix(const std::string &msg, const std::string &op_name) {
    const std::string needle = op_name + " failed on child: ";
    if (msg.compare(0, needle.size(), needle) == 0) {
        return msg.substr(needle.size());
    }
    return msg;
}

#if SIMPLER_HOST_STRACE
const char *endpoint_kind_name(WorkerEndpointKind kind) {
    switch (kind) {
    case WorkerEndpointKind::UNKNOWN:
        return "unknown";
    case WorkerEndpointKind::REMOTE_SUB:
        return "remote_sub";
    case WorkerEndpointKind::REMOTE_L3:
        return "remote_l3";
    case WorkerEndpointKind::REMOTE_L2:
        return "remote_l2";
    }
    return "unknown";
}

RunId trace_run_id(Ring *ring, TaskSlot task_slot) {
    if (ring == nullptr) return INVALID_RUN_ID;
    TaskSlotState *state = ring->slot_state(task_slot);
    return state == nullptr ? INVALID_RUN_ID : state->run_id;
}

uint64_t trace_callable_hash(Ring *ring, TaskSlot task_slot) {
    if (ring == nullptr) return 0;
    TaskSlotState *state = ring->slot_state(task_slot);
    if (state == nullptr) return 0;
    uint64_t hash = 0;
    std::memcpy(&hash, state->callable.digest.data(), sizeof(hash));
    return hash;
}

std::string
trace_dispatch_attrs(RunId run_id, const WorkerDispatch &dispatch, const WorkerEndpointCaps &caps, const char *role) {
    std::ostringstream attrs;
    attrs << "run_id=" << run_id << " task_slot=" << dispatch.task_slot << " group_index=" << dispatch.group_index
          << " worker_id=" << caps.worker_id << " dispatch_id=" << dispatch.dispatch_id
          << " endpoint_kind=" << endpoint_kind_name(caps.kind)
          << " prepare_only=" << static_cast<int>(dispatch.prepare_only) << " role=" << role;
    return attrs.str();
}

// The lease the dispatch's slot holds, read from the ring. Callers read this
// before publishing the frame: past that point the endpoint may retire the slot.
std::string trace_lease_attrs(Ring *ring, TaskSlot task_slot) {
    if (ring == nullptr) return "";
    const TaskSlotState *state = ring->slot_state(task_slot);
    if (state == nullptr) return "";
    std::ostringstream attrs;
    attrs << " slot_id=" << state->pipeline_lease.slot_id << " generation=" << state->pipeline_lease.generation;
    return attrs.str();
}
#endif

// Held back from a flush budget so the child has time to pack its report and
// this side to observe CONTROL_DONE. It shortens the child's wait relative to
// the parent's; it is not an ordering guarantee — the child's scheduling and
// reply can exceed it, and a request smaller than the margin leaves the child
// 1 ms. The parent's own timeout, poisoning and late-response ownership are
// what remain load-bearing when that happens.
constexpr uint64_t kChildFlushReplyMarginMs = 250;

// The child's stand-in for an unbounded wait. Its own budget is a millisecond
// count in an `int`, so "no deadline" is the largest count that fits rather
// than a sentinel the child would have to special-case.
constexpr uint64_t kUnboundedChildFlushBudgetMs = static_cast<uint64_t>(std::numeric_limits<int>::max());

}  // namespace

namespace {

[[noreturn]] void throw_unsupported_control(const char *op_name) {
    throw std::runtime_error(std::string(op_name) + " is not supported by this WorkerEndpoint");
}

}  // namespace

uint64_t WorkerEndpoint::control_committed_device_memory() {
    throw_unsupported_control("control_committed_device_memory");
}
DeviceMemoryInfo WorkerEndpoint::control_device_memory_info() {
    throw_unsupported_control("control_device_memory_info");
}
DfxFlushReport WorkerEndpoint::control_dfx_flush(double) { throw_unsupported_control("control_dfx_flush"); }
void WorkerEndpoint::control_prepare(const uint8_t *) { throw_unsupported_control("control_prepare"); }
void WorkerEndpoint::control_remote_prepare_register(
    remote_l3::RemoteRegistryTarget, CallableKind, const uint8_t *, const void *, size_t
) {
    throw_unsupported_control("control_remote_prepare_register");
}
void WorkerEndpoint::control_remote_commit_register(remote_l3::RemoteRegistryTarget, CallableKind, const uint8_t *) {
    throw_unsupported_control("control_remote_commit_register");
}
void WorkerEndpoint::control_remote_abort_register(remote_l3::RemoteRegistryTarget, CallableKind, const uint8_t *) {
    throw_unsupported_control("control_remote_abort_register");
}
void WorkerEndpoint::control_remote_unregister(remote_l3::RemoteRegistryTarget, CallableKind, const uint8_t *) {
    throw_unsupported_control("control_remote_unregister");
}
RemoteBufferHandle WorkerEndpoint::control_remote_malloc(size_t) { throw_unsupported_control("control_remote_malloc"); }
void WorkerEndpoint::control_remote_free(const RemoteBufferHandle &) {
    throw_unsupported_control("control_remote_free");
}
void WorkerEndpoint::control_remote_copy_to(const RemoteBufferHandle &, uint64_t, const void *, size_t) {
    throw_unsupported_control("control_remote_copy_to");
}
void WorkerEndpoint::control_remote_copy_from(void *, const RemoteBufferHandle &, uint64_t, size_t) {
    throw_unsupported_control("control_remote_copy_from");
}
RemoteBufferExport
WorkerEndpoint::control_remote_export(const RemoteBufferHandle &, uint64_t, uint64_t, uint32_t, const std::string &) {
    throw_unsupported_control("control_remote_export");
}
RemoteBufferHandle WorkerEndpoint::control_remote_import(int32_t, const RemoteBufferExport &, uint32_t) {
    throw_unsupported_control("control_remote_import");
}
void WorkerEndpoint::control_remote_release_import(const RemoteBufferHandle &) {
    throw_unsupported_control("control_remote_release_import");
}
std::vector<uint8_t> WorkerEndpoint::control_remote_resource(remote_l3::ControlName, const std::vector<uint8_t> &) {
    throw_unsupported_control("control_remote_resource");
}
// RAII guard for a POSIX shm segment: create on construction, unlink on
// destruction. mmaps the region so the staged blob can be memcpy'd in
// place; the mmap is released in the destructor as well. The shm is only
// unlinked once — children open by name *before* this guard is destroyed.

void WorkerEndpoint::submit_progress(Ring *, const WorkerDispatch &) {
    throw std::runtime_error("progress submission is not supported by this WorkerEndpoint");
}
bool WorkerEndpoint::poll_progress(WorkerEndpointProgress &) { return false; }
size_t WorkerEndpoint::available_request_transport() { return std::numeric_limits<size_t>::max(); }
bool WorkerEndpoint::activate_progress(RunId) { return false; }
void WorkerEndpoint::request_progress_stop() noexcept {}
void WorkerEndpoint::report_progress_error(const std::string &) { request_progress_stop(); }
bool WorkerEndpoint::report_submission_error(const WorkerDispatch &, const std::string &reason) {
    report_progress_error(reason);
    return false;
}

// =============================================================================
// WorkerThread — lifecycle
// =============================================================================

void WorkerThread::start(
    Ring *ring, const std::function<void(WorkerCompletion)> &on_complete,
    const std::function<void(WorkerDispatch)> &on_accept, const std::function<void(WorkerDispatch)> &on_staged,
    std::unique_ptr<WorkerEndpoint> endpoint
) {
    if (!endpoint) throw std::invalid_argument("WorkerThread::start: null endpoint");
    ring_ = ring;
    on_complete_ = on_complete;
    on_accept_ = on_accept;
    on_staged_ = on_staged;
    endpoint_ = std::move(endpoint);
    shutdown_ = false;
    if (endpoint_->caps().max_inflight_tasks == 0) {
        throw std::invalid_argument("WorkerThread::start: endpoint capacity is zero");
    }
    inflight_.store(0, std::memory_order_relaxed);
    execution_inflight_.store(0, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lane_lk(lane_mu_);
        // One active lane plus one staged lane per further run the endpoint may
        // hold, which is exactly the capacity it just published.
        lanes_.assign(endpoint_->caps().max_inflight_tasks, LaneState{});
        execution_ended_dispatch_ids_.assign(endpoint_->caps().max_inflight_tasks + MPI_RETAINED_RUN_RESERVE, 0);
        activation_scratch_.assign(endpoint_->caps().max_inflight_tasks, INVALID_RUN_ID);
    }
}

void WorkerThread::dispatch(WorkerDispatch d) {
    d.prepare_only = false;
    bool lane_occupied = false;
    {
        std::lock_guard<std::mutex> lane_lk(lane_mu_);
        LaneState &active = lane(LaneKind::ACTIVE);
        if (active.occupied) {
            lane_occupied = true;
        } else {
            active.occupied = true;
        }
    }
    if (lane_occupied) {
        complete_unpublished(d, "WorkerThread::dispatch: active lane is occupied");
        return;
    }
    SubmitDispatchResult result;
    try {
        result = submit_dispatch(d, kActiveLane);
    } catch (const std::exception &e) {
        release_lane_unconditional(kActiveLane);
        complete_unpublished(d, std::string("WorkerThread::dispatch: submit failed: ") + e.what());
        return;
    } catch (...) {
        release_lane_unconditional(kActiveLane);
        complete_unpublished(d, "WorkerThread::dispatch: submit failed");
        return;
    }
    // PUBLICATION_REPORTED included: this dispatch's terminal has already been
    // delivered, by the endpoint or by fail_submission, so reporting again here
    // would be a second completion for one task.
    if (result == SubmitDispatchResult::SUBMITTED || result == SubmitDispatchResult::PUBLICATION_REPORTED) return;
    release_lane_unconditional(kActiveLane);
    if (result == SubmitDispatchResult::STOPPING) {
        complete_unpublished(d, "WorkerThread::dispatch: worker is stopping");
    } else {
        complete_unpublished(d, "WorkerThread::dispatch: endpoint capacity exceeded");
    }
}

void WorkerThread::dispatch_prepared(WorkerDispatch d) {
    d.prepare_only = true;
    if (!caps().supports_frame_staging) {
        complete_unpublished(d, "WorkerThread::dispatch_prepared: endpoint does not support frame staging");
        return;
    }
    if (ring_ == nullptr) {
        complete_unpublished(d, "WorkerThread::dispatch_prepared: null ring");
        return;
    }
    TaskSlotState *slot = ring_->slot_state(d.task_slot);
    if (slot == nullptr || slot->run_id == INVALID_RUN_ID) {
        complete_unpublished(d, "WorkerThread::dispatch_prepared: dispatch has no run identity");
        return;
    }
    size_t staged_index = 0;
    {
        std::lock_guard<std::mutex> lane_lk(lane_mu_);
        staged_index = free_staged_lane_locked();
        if (staged_index < lanes_.size()) {
            LaneState &staged = lane_at(staged_index);
            staged.occupied = true;
            staged.run_id = slot->run_id;
        }
    }
    if (staged_index >= lanes_.size()) {
        complete_unpublished(d, "WorkerThread::dispatch_prepared: worker has no free staged lane");
        return;
    }
    SubmitDispatchResult result;
    try {
        result = submit_dispatch(d, staged_index, slot->run_id);
    } catch (const std::exception &e) {
        release_lane_unconditional(staged_index);
        complete_unpublished(d, std::string("WorkerThread::dispatch_prepared: submit failed: ") + e.what());
        return;
    } catch (...) {
        release_lane_unconditional(staged_index);
        complete_unpublished(d, "WorkerThread::dispatch_prepared: submit failed");
        return;
    }
    // See the ordinary lane on PUBLICATION_REPORTED.
    if (result == SubmitDispatchResult::SUBMITTED || result == SubmitDispatchResult::PUBLICATION_REPORTED) return;
    release_lane_unconditional(staged_index);
    if (result == SubmitDispatchResult::STOPPING) {
        complete_unpublished(d, "WorkerThread::dispatch_prepared: worker is stopping");
    } else if (result == SubmitDispatchResult::CAPACITY_EXCEEDED) {
        complete_unpublished(d, "WorkerThread::dispatch_prepared: endpoint capacity exceeded");
    } else {
        complete_unpublished(d, "WorkerThread::dispatch_prepared: staged lane identity changed before submission");
    }
}

WorkerThread::SubmitDispatchResult
WorkerThread::submit_dispatch(WorkerDispatch d, size_t lane_index, RunId expected_run_id) {
#if SIMPLER_HOST_STRACE
    const bool trace_enabled = simpler::host_trace::enabled();
    const int64_t trace_start_ns = trace_enabled ? simpler::host_trace::now_ns() : 0;
#endif
    std::unique_lock<std::mutex> admission_lk(admission_mu_);
    if (shutdown_.load(std::memory_order_acquire)) {
        return SubmitDispatchResult::STOPPING;
    }
    if (execution_inflight_.load(std::memory_order_acquire) >= endpoint_->caps().max_inflight_tasks) {
        return SubmitDispatchResult::CAPACITY_EXCEEDED;
    }
    d.dispatch_id = next_dispatch_id_;
    {
        std::lock_guard<std::mutex> lane_lk(lane_mu_);
        LaneState &dispatch_lane = lane_at(lane_index);
        if (!dispatch_lane.occupied || dispatch_lane.dispatch_id != 0 ||
            (expected_run_id != INVALID_RUN_ID && dispatch_lane.run_id != expected_run_id)) {
            return SubmitDispatchResult::STAGED_IDENTITY_CHANGED;
        }
        dispatch_lane.dispatch_id = d.dispatch_id;
    }
    ++next_dispatch_id_;
    inflight_.fetch_add(1, std::memory_order_release);
    execution_inflight_.fetch_add(1, std::memory_order_release);
    // Capture while this dispatch owns the slot. A later terminal callback may
    // consume it; observation propagation must not look through it afterward.
    const TaskSlotState *const task = ring_->slot_state(d.task_slot);
    const RunId run_id = task == nullptr ? INVALID_RUN_ID : task->run_id;
#if SIMPLER_HOST_STRACE
    RunId trace_run = INVALID_RUN_ID;
    uint64_t trace_hash = 0;
    std::string trace_lease;
    if (trace_enabled) {
        trace_run = trace_run_id(ring_, d.task_slot);
        trace_hash = trace_callable_hash(ring_, d.task_slot);
        trace_lease = trace_lease_attrs(ring_, d.task_slot);
    }
#endif
    bool published = true;
    try {
        endpoint_->submit_progress(ring_, d);
    } catch (const std::exception &e) {
        published = false;
        fail_submission(d, std::string("submit_progress failed: ") + e.what());
    } catch (...) {
        published = false;
        fail_submission(d, "submit_progress failed with unknown exception");
    }
    admission_lk.unlock();
    if (published) {
        try {
            // A request before publication persists on RunState; one after
            // this query sees the now-installed entry in its immediate scan.
            if (observation_demand_ && observation_demand_(run_id)) endpoint_->request_observation(run_id);
            endpoint_->progress_observations();
        } catch (const std::exception &e) {
            fail_progress_driver(std::string("observation publication failed: ") + e.what());
        } catch (...) {
            fail_progress_driver("observation publication failed with unknown exception");
        }
    }
#if SIMPLER_HOST_STRACE
    if (trace_enabled) {
        const int64_t trace_end_ns = simpler::host_trace::now_ns();
        const std::string trace_attrs =
            trace_dispatch_attrs(trace_run, d, endpoint_->caps(), "scheduler") + trace_lease;
        simpler::host_trace::emit(
            simpler::host_trace::host_span_name(simpler::host_trace::HostSpan::Dispatch), trace_run, trace_hash, 0,
            trace_start_ns, trace_end_ns - trace_start_ns, trace_attrs.c_str()
        );
    }
#endif
    // fail_submission has already delivered this dispatch's terminal and stopped
    // the worker, so the caller must not report it again — but it is not a
    // submission either, and saying so is what lets the caller distinguish a run
    // that is live from one that is already failed.
    return published ? SubmitDispatchResult::SUBMITTED : SubmitDispatchResult::PUBLICATION_REPORTED;
}

bool WorkerThread::activate_prepared(RunId run_id) {
    if (run_id == INVALID_RUN_ID) return false;
    std::lock_guard<std::mutex> admission_lk(admission_mu_);
    if (shutdown_.load(std::memory_order_acquire)) return false;
    std::lock_guard<std::mutex> lane_lk(lane_mu_);
    LaneState &active = lane(LaneKind::ACTIVE);
    const size_t staged_index = staged_lane_of_locked(run_id);
    if (staged_index >= lanes_.size() || active.occupied) return false;
    LaneState &staged = lane_at(staged_index);
    if (staged.dispatch_id == 0) return false;
    active = staged;
    active.activation_requested = true;
    staged = {};
    return true;
}

bool WorkerThread::authorize_staged_launch(RunId run_id) {
    if (run_id == INVALID_RUN_ID) return false;
    std::lock_guard<std::mutex> admission_lk(admission_mu_);
    if (shutdown_.load(std::memory_order_acquire)) return false;
    std::lock_guard<std::mutex> lane_lk(lane_mu_);
    const size_t staged_index = staged_lane_of_locked(run_id);
    if (staged_index >= lanes_.size()) return false;
    LaneState &staged = lane_at(staged_index);
    if (staged.dispatch_id == 0) return false;
    // Only a natively prepared frame holds work that can be ordered behind
    // another run. A validated-only one fell back to depth one at the child, and
    // a frame whose staging has not been observed yet has said nothing at all;
    // both take the ordinary path when they reach the front.
    if (staged.preparation_disposition != WorkerPreparationDisposition::NATIVE_PREPARED) return false;
    if (staged.activation_requested) return false;
    staged.activation_requested = true;
    return true;
}

bool WorkerThread::has_staged_run(RunId run_id) const {
    std::lock_guard<std::mutex> lane_lk(lane_mu_);
    return staged_lane_of_locked(run_id) < lanes_.size();
}

bool WorkerThread::can_stage() const {
    const WorkerEndpointCaps &endpoint_caps = caps();
    if (!endpoint_caps.supports_frame_staging) return false;
    if (execution_inflight_.load(std::memory_order_acquire) >= endpoint_caps.max_inflight_tasks) return false;
    {
        std::lock_guard<std::mutex> lane_lk(lane_mu_);
        if (free_staged_lane_locked() >= lanes_.size()) return false;
    }
    // Transport is bounded independently of the grant, so a staging that found
    // no frame is ordinary saturation rather than a fault, and this is where it
    // is answered: before a task is claimed, by the admitter, which then simply
    // asks again next round.
    //
    // What makes this answer still true at the publication it gates — see
    // `can_dispatch` for the same argument — is that `Scheduler::dispatch_claimed`
    // is the only caller of `dispatch` and `dispatch_prepared`, so every
    // publication into every endpoint happens on the scheduler's own thread. The
    // only other party that touches frame ownership is the child, whose
    // acknowledgement can only free a frame. Availability therefore cannot fall
    // between this gate and its own publication, and a second publication in the
    // same round re-reads it after the first has marked its frame published.
    //
    // Queried outside lane_mu_: progress() takes the endpoint's locks and then
    // the lane's, so holding the lane lock across this call would invert that.
    return endpoint_->available_request_transport() > 0;
}

bool WorkerThread::can_dispatch() const {
    // The ordinary lane's own gate, and the reason it exists: `idle()` answers
    // only for the lane, so the publication caller that does not consult
    // `can_stage` had no transport term at all and was the one that could reach
    // `submit_progress` with nowhere to write. Both gates now ask the same
    // question before anything is claimed; see `can_stage` for why the answer
    // survives to the publication.
    {
        std::lock_guard<std::mutex> lane_lk(lane_mu_);
        if (lane(LaneKind::ACTIVE).occupied) return false;
    }
    return endpoint_->available_request_transport() > 0;
}

bool WorkerThread::idle() const {
    std::lock_guard<std::mutex> lane_lk(lane_mu_);
    return !lane(LaneKind::ACTIVE).occupied;
}

void WorkerThread::release_lane(size_t lane_index, uint64_t dispatch_id) {
    std::lock_guard<std::mutex> lane_lk(lane_mu_);
    LaneState &dispatch_lane = lane_at(lane_index);
    if (dispatch_lane.dispatch_id == dispatch_id) dispatch_lane = {};
}

void WorkerThread::release_lane_unconditional(size_t lane_index) {
    std::lock_guard<std::mutex> lane_lk(lane_mu_);
    lane_at(lane_index) = {};
}

void WorkerThread::complete_unpublished(WorkerDispatch dispatch, const std::string &error_message) {
    try {
        if (on_accept_) on_accept_(dispatch);
    } catch (...) {
        // The endpoint-publication error remains the primary task failure.
    }
    on_complete_(
        WorkerCompletion{dispatch.task_slot, dispatch.group_index, EndpointOutcome::ENDPOINT_FAILURE, error_message}
    );
}

void WorkerThread::stop() {
    std::lock_guard<std::mutex> admission_lk(admission_mu_);
    shutdown_.store(true, std::memory_order_release);
}

void WorkerThread::shutdown_child() {
    if (endpoint_) endpoint_->shutdown_child();
}

const WorkerEndpointCaps &WorkerThread::caps() const {
    if (!endpoint_) throw std::runtime_error("WorkerThread::caps: null endpoint");
    return endpoint_->caps();
}

int32_t WorkerThread::worker_id() const { return caps().worker_id; }

// =============================================================================
// WorkerThread — Scheduler-owned endpoint progress
// =============================================================================

void WorkerThread::progress() {
    if (shutdown_.load(std::memory_order_acquire)) {
        // A child finishing a control handler may overwrite an earlier stop
        // state, so the request remains level-triggered until terminalization.
        endpoint_->request_progress_stop();
    }

    bool changed = false;
    // Every lane, oldest first. Only the active lane can hold an activation
    // while the launch depth is one; above it, a staged run authorized to
    // launch early keeps its own lane — the predecessor still owns the active
    // one — so its activation has to be published from there, and so does the
    // one behind it when the depth allows a third.
    // Reused rather than allocated: this runs on every scheduler progress tick,
    // once per worker, and the fixed array it replaced allocated nothing. Owned
    // by the progress thread alone — `WorkerManager::progress` is reached only
    // from the scheduler loop, under its loop mutex — and its last use here
    // precedes every callout that could re-enter, so nothing observes it
    // half-written. Sized in `start` alongside `lanes_`, whose count is fixed
    // from then on.
    std::vector<RunId> &activate = activation_scratch_;
    std::fill(activate.begin(), activate.end(), INVALID_RUN_ID);
    {
        std::lock_guard<std::mutex> admission_lk(admission_mu_);
        if (!shutdown_.load(std::memory_order_acquire)) {
            {
                std::lock_guard<std::mutex> lane_lk(lane_mu_);
                for (size_t index = 0; index < lanes_.size(); ++index) {
                    const LaneState &dispatch_lane = lanes_[index];
                    if (dispatch_lane.occupied && dispatch_lane.activation_requested &&
                        !dispatch_lane.activation_handed_off) {
                        activate[index] = dispatch_lane.run_id;
                    }
                }
            }
            for (size_t index = 0; index < activate.size(); ++index) {
                if (activate[index] == INVALID_RUN_ID) continue;
                try {
                    if (endpoint_->activate_progress(activate[index])) {
                        changed = true;
                        std::lock_guard<std::mutex> lane_lk(lane_mu_);
                        LaneState &dispatch_lane = lanes_[index];
                        if (dispatch_lane.occupied && dispatch_lane.run_id == activate[index]) {
                            dispatch_lane.activation_handed_off = true;
                        }
                    }
                } catch (const std::exception &e) {
                    fail_progress_driver(std::string("activate_progress failed: ") + e.what());
                } catch (...) {
                    fail_progress_driver("activate_progress failed with unknown exception");
                }
            }
        }
    }

    WorkerEndpointProgress progress;
    try {
        if (endpoint_->poll_progress(progress)) {
            changed = true;
            finish_progress_dispatch(progress);
        }
    } catch (const std::exception &e) {
        fail_progress_driver(std::string("poll_progress failed: ") + e.what());
    } catch (...) {
        fail_progress_driver("poll_progress failed with unknown exception");
    }
    // Parent policy queries may take runs_mu_. Keep them outside the outer
    // admission lock above, not merely outside the endpoint's progress lock.
    try {
        if (changed) endpoint_->progress_observations();
    } catch (const std::exception &e) {
        fail_progress_driver(std::string("observation progress failed: ") + e.what());
    } catch (...) {
        fail_progress_driver("observation progress failed with unknown exception");
    }
}

void WorkerThread::fail_submission(const WorkerDispatch &dispatch, const std::string &reason) {
    shutdown_.store(true, std::memory_order_release);
    bool endpoint_owned = false;
    try {
        endpoint_owned = endpoint_->report_submission_error(dispatch, reason);
    } catch (...) {
        endpoint_->request_progress_stop();
    }
    if (endpoint_owned) return;

    WorkerEndpointProgress progress;
    progress.kind = WorkerProgressKind::COMPLETED;
    progress.dispatch = dispatch;
    progress.completion = WorkerCompletion{
        dispatch.task_slot, dispatch.group_index, EndpointOutcome::ENDPOINT_FAILURE,
        "WorkerThread endpoint rejected publication: " + reason
    };
    finish_progress_dispatch(progress);
}

void WorkerThread::finish_progress_dispatch(const WorkerEndpointProgress &progress) {
    const WorkerDispatch &dispatch = progress.dispatch;
    if (progress.kind == WorkerProgressKind::FRAME_STAGED) {
        // The endpoint already owns the prepared frame. This cursor-only event
        // keeps the progress poll moving; acceptance, completion, and inflight
        // ownership intentionally remain unchanged until activation/terminal.
        //
        // What it does settle is whether that frame can be launched early at
        // all. Staging admits a validated-only frame too, and such a frame fell
        // back to depth one at the child: it holds no native preparation, so
        // authorizing it would spend an activation the child then declines.
        // Recording the disposition here is what lets the authorization refuse.
        {
            std::lock_guard<std::mutex> lane_lk(lane_mu_);
            const size_t staged_index = staged_lane_for_dispatch_locked(dispatch.dispatch_id);
            if (staged_index < lanes_.size()) {
                lane_at(staged_index).preparation_disposition = progress.preparation_disposition;
            }
        }
        // Announced because this is one of the two orders in which a staged run
        // can become launchable early: the run ahead of it may already have had
        // every dispatch accepted, and then nothing later says so. The callback
        // is non-throwing by contract, and a throw here would take the progress
        // driver down, so it is contained.
        if (on_staged_) {
            try {
                on_staged_(dispatch);
            } catch (...) {}
        }
        return;
    }

    if (progress.kind == WorkerProgressKind::ACCEPTED) {
        if (!accepted_dispatch_ids_.insert(dispatch.dispatch_id).second) return;
        try {
            if (on_accept_) on_accept_(dispatch);
        } catch (const std::exception &e) {
            accept_errors_[dispatch.dispatch_id] = std::string("WorkerThread accept fence failed: ") + e.what();
        } catch (...) {
            accept_errors_[dispatch.dispatch_id] = "WorkerThread accept fence failed with unknown exception";
        }
        return;
    }

    if (progress.kind == WorkerProgressKind::ENDED) {
        auto ended =
            std::find(execution_ended_dispatch_ids_.begin(), execution_ended_dispatch_ids_.end(), dispatch.dispatch_id);
        if (ended != execution_ended_dispatch_ids_.end()) return;
        auto available = std::find(execution_ended_dispatch_ids_.begin(), execution_ended_dispatch_ids_.end(), 0);
        if (available == execution_ended_dispatch_ids_.end()) {
            fail_progress_driver("physical-end ledger exceeds the endpoint entry grant");
            return;
        }
        *available = dispatch.dispatch_id;
        {
            std::lock_guard<std::mutex> lane_lk(lane_mu_);
            for (LaneState &dispatch_lane : lanes_) {
                if (dispatch_lane.occupied && dispatch_lane.dispatch_id == dispatch.dispatch_id) {
                    dispatch_lane = {};
                    break;
                }
            }
        }
        execution_inflight_.fetch_sub(1, std::memory_order_acq_rel);
        if (on_ended_) on_ended_(progress.completion);
        return;
    }

#if SIMPLER_HOST_STRACE
    const bool trace_enabled = simpler::host_trace::enabled();
    RunId trace_run = INVALID_RUN_ID;
    uint64_t trace_hash = 0;
    std::string complete_attrs;
    if (trace_enabled) {
        trace_run = trace_run_id(ring_, dispatch.task_slot);
        trace_hash = trace_callable_hash(ring_, dispatch.task_slot);
        complete_attrs = trace_dispatch_attrs(trace_run, dispatch, endpoint_->caps(), "worker");
    }
#endif
    WorkerCompletion completion = progress.completion;
    if (accepted_dispatch_ids_.erase(dispatch.dispatch_id) == 0) {
        // This advances only the run-level waiter after a terminal endpoint
        // result. It does not manufacture the per-frame launch marker: that
        // sticky word is published exclusively by the native launch path.
        try {
            if (on_accept_) on_accept_(dispatch);
        } catch (const std::exception &e) {
            accept_errors_[dispatch.dispatch_id] = std::string("WorkerThread accept fence failed: ") + e.what();
        } catch (...) {
            accept_errors_[dispatch.dispatch_id] = "WorkerThread accept fence failed with unknown exception";
        }
    }
    auto accept_error = accept_errors_.find(dispatch.dispatch_id);
    if (accept_error != accept_errors_.end()) {
        if (completion.outcome == EndpointOutcome::SUCCESS) {
            completion.outcome = EndpointOutcome::ENDPOINT_FAILURE;
            completion.error_message = accept_error->second;
        }
        accept_errors_.erase(accept_error);
    }

#if SIMPLER_HOST_STRACE
    std::optional<simpler::host_trace::SpanScope> complete_trace;
    if (trace_enabled) {
        complete_attrs += " outcome=" + std::to_string(static_cast<int32_t>(completion.outcome));
        complete_trace.emplace(
            simpler::host_trace::host_span_name(simpler::host_trace::HostSpan::Complete), trace_run, trace_hash, 0,
            std::move(complete_attrs)
        );
    }
#endif
    on_complete_(std::move(completion));
    {
        std::lock_guard<std::mutex> lane_lk(lane_mu_);
        for (LaneState &dispatch_lane : lanes_) {
            if (dispatch_lane.occupied && dispatch_lane.dispatch_id == dispatch.dispatch_id) {
                dispatch_lane = {};
                break;
            }
        }
    }
    auto ended =
        std::find(execution_ended_dispatch_ids_.begin(), execution_ended_dispatch_ids_.end(), dispatch.dispatch_id);
    if (ended == execution_ended_dispatch_ids_.end()) execution_inflight_.fetch_sub(1, std::memory_order_acq_rel);
    else *ended = 0;
    inflight_.fetch_sub(1, std::memory_order_acq_rel);
}

void WorkerThread::fail_progress_driver(const std::string &reason) noexcept {
    shutdown_.store(true, std::memory_order_release);
    try {
        endpoint_->report_progress_error(reason);
    } catch (...) {
        endpoint_->request_progress_stop();
    }
}

void WorkerManager::add_next_level_endpoint(std::unique_ptr<WorkerEndpoint> endpoint) {
    if (!endpoint) throw std::invalid_argument("WorkerManager::add_next_level_endpoint: null endpoint");
    next_level_endpoint_entries_.push_back(std::move(endpoint));
}

void WorkerManager::add_sub_endpoint(std::unique_ptr<WorkerEndpoint> endpoint) {
    if (!endpoint || endpoint->caps().kind != WorkerEndpointKind::REMOTE_SUB || endpoint->caps().worker_id < 0)
        throw std::invalid_argument("WorkerManager: SUB registration requires a SUB endpoint with a stable worker id");
    for (const auto &existing : sub_endpoint_entries_) {
        if (existing->caps().worker_id == endpoint->caps().worker_id)
            throw std::invalid_argument("WorkerManager: duplicate SUB worker id");
    }
    sub_endpoint_entries_.push_back(std::move(endpoint));
}

void WorkerManager::control_sub(
    int32_t worker_id, remote_l3::ControlName control, const std::vector<uint8_t> &payload
) {
    WorkerThread *worker = get_worker_by_id(WorkerType::SUB, worker_id);
    if (!worker || worker->caps().kind != WorkerEndpointKind::REMOTE_SUB)
        throw std::runtime_error("SUB control requires a live MPI SUB worker");
    worker->control_remote_resource(control, payload);
}

void WorkerManager::start(
    Ring *ring, const OnCompleteFn &on_complete, const OnAcceptFn &on_accept, const OnStagedFn &on_staged,
    const OnCompleteFn &on_ended, const std::function<bool(RunId)> &observation_demand,
    const std::function<bool(RunId)> &activation_permission
) {
    if (ring == nullptr) throw std::invalid_argument("WorkerManager::start: null ring");

    std::vector<int32_t> next_level_worker_ids;
    next_level_worker_ids.reserve(next_level_endpoint_entries_.size());
    auto register_next_level_worker_id = [&](int32_t worker_id) {
        if (worker_id < 0) {
            throw std::runtime_error("WorkerManager::start: NEXT_LEVEL worker must have a stable worker_id");
        }
        if (std::find(next_level_worker_ids.begin(), next_level_worker_ids.end(), worker_id) !=
            next_level_worker_ids.end()) {
            throw std::runtime_error(
                "WorkerManager::start: duplicate NEXT_LEVEL worker_id " + std::to_string(worker_id)
            );
        }
        next_level_worker_ids.push_back(worker_id);
    };
    for (const auto &endpoint : next_level_endpoint_entries_) {
        register_next_level_worker_id(endpoint->caps().worker_id);
    }

    auto attach = [&](auto &entries, auto &threads) {
        for (auto &endpoint : entries) {
            auto wt = std::make_unique<WorkerThread>();
            wt->start(ring, on_complete, on_accept, on_staged, std::move(endpoint));
            wt->set_on_ended(on_ended);
            wt->set_observation_demand(observation_demand);
            wt->set_activation_permission(activation_permission);
            threads.push_back(std::move(wt));
        }
        entries.clear();
    };
    attach(next_level_endpoint_entries_, next_level_threads_);
    attach(sub_endpoint_entries_, sub_threads_);
}

void WorkerManager::stop_workers() {
    for (auto &wt : next_level_threads_)
        wt->stop();
    for (auto &wt : sub_threads_)
        wt->stop();
}

void WorkerManager::stop() {
    stop_workers();
    // Stop admission on every endpoint before asking any child to exit.  In
    // particular, direct-MPI L3 ranks have no out-of-band session owner: their
    // command loops leave only after this lifecycle SHUTDOWN reaches them.
    // Notify every lane before destroying any endpoint or its transport.
    for (auto &wt : next_level_threads_)
        wt->shutdown_child();
    for (auto &wt : sub_threads_)
        wt->shutdown_child();
    next_level_threads_.clear();
    sub_threads_.clear();
}

void WorkerManager::progress() {
    for (auto &worker : next_level_threads_)
        worker->progress();
    for (auto &worker : sub_threads_)
        worker->progress();
}

void WorkerManager::request_peer_cancel(RunId run_id) {
    if (run_id == INVALID_RUN_ID) return;
    for (auto &worker : next_level_threads_)
        worker->request_peer_cancel(run_id);
}

void WorkerManager::request_observation(RunId run_id) {
    // The worker list is fixed from startup until operation leases drain.
    // A wait request allocates nothing and never waits for a control reply.
    for (auto &worker : next_level_threads_)
        worker->request_observation(run_id);
}

WorkerThread *WorkerManager::get_worker_by_id(WorkerType type, int32_t worker_id) const {
    auto &threads = (type == WorkerType::NEXT_LEVEL) ? next_level_threads_ : sub_threads_;
    for (auto &wt : threads) {
        if (wt->worker_id() == worker_id) return wt.get();
    }
    return nullptr;
}

std::vector<int32_t> WorkerManager::next_level_worker_ids() const {
    std::vector<int32_t> worker_ids;
    worker_ids.reserve(next_level_threads_.size());
    for (const auto &worker : next_level_threads_) {
        worker_ids.push_back(worker->worker_id());
    }
    return worker_ids;
}

WorkerThread *WorkerManager::pick_idle_sub_excluding(const std::vector<WorkerThread *> &exclude) const {
    for (const auto &wt : sub_threads_) {
        if (!wt->idle()) continue;
        bool excluded = false;
        for (auto *ex : exclude) {
            if (ex == wt.get()) {
                excluded = true;
                break;
            }
        }
        if (!excluded) return wt.get();
    }
    return nullptr;
}

// =============================================================================
// Compute the child flush deadline before encoding an MPI control request.
uint64_t child_dfx_flush_budget_ms(double timeout_s) {
    if (std::isnan(timeout_s)) {
        throw std::runtime_error("control_dfx_flush: timeout is not a number");
    }
    // The child's own budget travels in a0, so its native flush is bounded by
    // the caller's budget rather than by a ceiling of its own.
    //
    //   negative   unbounded, the convention `run_control_command` uses. The
    //              child's half is the largest millisecond count its `int`
    //              holds: finite, and far past any real flush.
    //   < 1 ms     refused here, before a frame byte is written. There is no
    //              time in which to flush, and issuing a command whose
    //              deadline has already passed would poison an otherwise
    //              healthy endpoint. Reachable: both callers hand out a
    //              clamped remaining budget, and zero is one of its values.
    //   finite     the request less `kChildFlushReplyMarginMs`, floored at
    //              1 ms. Shorter than this thread's wait, which makes a
    //              reported failure the likely answer and not a guaranteed
    //              one — the wait below still times out and poisons when the
    //              child does not answer in time, and that poison is what
    //              keeps a late reply away from a frame somebody else owns.
    //   huge       clamped to the same `int` ceiling, so no narrowing turns a
    //              long budget into a short one.
    uint64_t child_budget_ms = kUnboundedChildFlushBudgetMs;
    if (timeout_s >= 0.0) {
        const double requested_ms = timeout_s * 1000.0;
        if (requested_ms < 1.0) {
            throw std::runtime_error(
                "control_dfx_flush: no remaining budget to flush in; the close or flush deadline is already spent"
            );
        }
        const double budget_ms = requested_ms - static_cast<double>(kChildFlushReplyMarginMs);
        const double kMaxChildBudgetMs = static_cast<double>(kUnboundedChildFlushBudgetMs);
        child_budget_ms = budget_ms < 1.0               ? 1ULL :
                          budget_ms > kMaxChildBudgetMs ? kUnboundedChildFlushBudgetMs :
                                                          static_cast<uint64_t>(budget_ms);
    }
    return child_budget_ms;
}

uint64_t WorkerThread::control_committed_device_memory() {
    if (!endpoint_) throw std::runtime_error("control_committed_device_memory: null endpoint");
    return endpoint_->control_committed_device_memory();
}

DeviceMemoryInfo WorkerThread::control_device_memory_info() {
    if (!endpoint_) throw std::runtime_error("control_device_memory_info: null endpoint");
    return endpoint_->control_device_memory_info();
}

DfxFlushReport WorkerThread::control_dfx_flush(double timeout_s) {
    if (!endpoint_) throw std::runtime_error("control_dfx_flush: null endpoint");
    return endpoint_->control_dfx_flush(timeout_s);
}

void WorkerThread::control_prepare(const uint8_t *digest) {
    if (!endpoint_) throw std::runtime_error("control_prepare: null endpoint");
    endpoint_->control_prepare(digest);
}

void WorkerThread::control_remote_prepare_register(
    remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind, const uint8_t *digest,
    const void *payload, size_t payload_size
) {
    if (!endpoint_) throw std::runtime_error("control_remote_prepare_register: null endpoint");
    endpoint_->control_remote_prepare_register(target_registry, callable_kind, digest, payload, payload_size);
}

void WorkerThread::control_remote_commit_register(
    remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind, const uint8_t *digest
) {
    if (!endpoint_) throw std::runtime_error("control_remote_commit_register: null endpoint");
    endpoint_->control_remote_commit_register(target_registry, callable_kind, digest);
}

void WorkerThread::control_remote_abort_register(
    remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind, const uint8_t *digest
) {
    if (!endpoint_) throw std::runtime_error("control_remote_abort_register: null endpoint");
    endpoint_->control_remote_abort_register(target_registry, callable_kind, digest);
}

void WorkerThread::control_remote_unregister(
    remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind, const uint8_t *digest
) {
    if (!endpoint_) throw std::runtime_error("control_remote_unregister: null endpoint");
    endpoint_->control_remote_unregister(target_registry, callable_kind, digest);
}

RemoteBufferHandle WorkerThread::control_remote_malloc(size_t size) {
    if (!endpoint_) throw std::runtime_error("control_remote_malloc: null endpoint");
    return endpoint_->control_remote_malloc(size);
}

void WorkerThread::control_remote_free(const RemoteBufferHandle &handle) {
    if (!endpoint_) throw std::runtime_error("control_remote_free: null endpoint");
    endpoint_->control_remote_free(handle);
}

void WorkerThread::control_remote_copy_to(
    const RemoteBufferHandle &handle, uint64_t offset, const void *src, size_t size
) {
    if (!endpoint_) throw std::runtime_error("control_remote_copy_to: null endpoint");
    endpoint_->control_remote_copy_to(handle, offset, src, size);
}

void WorkerThread::control_remote_copy_from(void *dst, const RemoteBufferHandle &handle, uint64_t offset, size_t size) {
    if (!endpoint_) throw std::runtime_error("control_remote_copy_from: null endpoint");
    endpoint_->control_remote_copy_from(dst, handle, offset, size);
}

RemoteBufferExport WorkerThread::control_remote_export(
    const RemoteBufferHandle &handle, uint64_t offset, uint64_t size, uint32_t access_flags,
    const std::string &transport_profile
) {
    if (!endpoint_) throw std::runtime_error("control_remote_export: null endpoint");
    return endpoint_->control_remote_export(handle, offset, size, access_flags, transport_profile);
}

RemoteBufferHandle WorkerThread::control_remote_import(
    int32_t importer_worker_id, const RemoteBufferExport &export_desc, uint32_t requested_access_flags
) {
    if (!endpoint_) throw std::runtime_error("control_remote_import: null endpoint");
    return endpoint_->control_remote_import(importer_worker_id, export_desc, requested_access_flags);
}

void WorkerThread::control_remote_release_import(const RemoteBufferHandle &handle) {
    if (!endpoint_) throw std::runtime_error("control_remote_release_import: null endpoint");
    endpoint_->control_remote_release_import(handle);
}

std::vector<uint8_t>
WorkerThread::control_remote_resource(remote_l3::ControlName control_name, const std::vector<uint8_t> &command_bytes) {
    if (!endpoint_) throw std::runtime_error("control_remote_resource: null endpoint");
    return endpoint_->control_remote_resource(control_name, command_bytes);
}

bool WorkerManager::any_busy() const {
    for (auto &wt : next_level_threads_)
        if (wt->busy()) return true;
    for (auto &wt : sub_threads_)
        if (wt->busy()) return true;
    return false;
}

bool WorkerManager::has_staged_run(RunId run_id) const {
    for (const auto &worker : next_level_threads_)
        if (worker->has_staged_run(run_id)) return true;
    return false;
}

bool WorkerManager::activate_prepared_run(RunId run_id) {
    bool activated = false;
    for (const auto &worker : next_level_threads_)
        activated = worker->activate_prepared(run_id) || activated;
    return activated;
}

bool WorkerManager::authorize_staged_launch(RunId run_id) {
    bool authorized = false;
    for (const auto &worker : next_level_threads_)
        authorized = worker->authorize_staged_launch(run_id) || authorized;
    return authorized;
}

// =============================================================================
// Dynamic register/unregister broadcast (POSIX shm staging + parallel fan-out)
// =============================================================================

namespace {

// Process-wide monotonic counter so concurrent broadcasts do not collide on shm
// name. Atomic increment is enough — no need to lock.
std::atomic<uint64_t> g_shm_counter{0};

}  // namespace

void WorkerManager::control_prepare(int worker_id, const uint8_t *digest) {
    auto *wt = get_worker_by_id(WorkerType::NEXT_LEVEL, worker_id);
    if (wt == nullptr) {
        throw std::runtime_error("control_prepare: invalid worker_id " + std::to_string(worker_id));
    }
    wt->control_prepare(digest);
}

ControlResult WorkerManager::control_remote_prepare_register(
    int worker_id, remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind, const void *payload,
    size_t payload_size, const uint8_t *digest
) {
    ControlResult result{"NEXT_LEVEL", static_cast<int32_t>(worker_id), false, ""};
    WorkerThread *wt = get_worker_by_id(WorkerType::NEXT_LEVEL, worker_id);
    if (wt == nullptr) {
        result.error_message = "invalid worker_id " + std::to_string(worker_id);
        return result;
    }
    try {
        wt->control_remote_prepare_register(target_registry, callable_kind, digest, payload, payload_size);
        result.ok = true;
    } catch (const std::exception &e) {
        result.error_message = strip_control_prefix(e.what(), "control_remote_prepare_register");
    }
    return result;
}

ControlResult WorkerManager::control_remote_commit_register(
    int worker_id, remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind, const uint8_t *digest
) {
    ControlResult result{"NEXT_LEVEL", static_cast<int32_t>(worker_id), false, ""};
    WorkerThread *wt = get_worker_by_id(WorkerType::NEXT_LEVEL, worker_id);
    if (wt == nullptr) {
        result.error_message = "invalid worker_id " + std::to_string(worker_id);
        return result;
    }
    try {
        wt->control_remote_commit_register(target_registry, callable_kind, digest);
        result.ok = true;
    } catch (const std::exception &e) {
        result.error_message = strip_control_prefix(e.what(), "control_remote_commit_register");
    }
    return result;
}

ControlResult WorkerManager::control_remote_abort_register(
    int worker_id, remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind, const uint8_t *digest
) {
    ControlResult result{"NEXT_LEVEL", static_cast<int32_t>(worker_id), false, ""};
    WorkerThread *wt = get_worker_by_id(WorkerType::NEXT_LEVEL, worker_id);
    if (wt == nullptr) {
        result.error_message = "invalid worker_id " + std::to_string(worker_id);
        return result;
    }
    try {
        wt->control_remote_abort_register(target_registry, callable_kind, digest);
        result.ok = true;
    } catch (const std::exception &e) {
        result.error_message = strip_control_prefix(e.what(), "control_remote_abort_register");
    }
    return result;
}

ControlResult WorkerManager::control_remote_unregister(
    int worker_id, remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind, const uint8_t *digest
) {
    ControlResult result{"NEXT_LEVEL", static_cast<int32_t>(worker_id), false, ""};
    WorkerThread *wt = get_worker_by_id(WorkerType::NEXT_LEVEL, worker_id);
    if (wt == nullptr) {
        result.error_message = "invalid worker_id " + std::to_string(worker_id);
        return result;
    }
    try {
        wt->control_remote_unregister(target_registry, callable_kind, digest);
        result.ok = true;
    } catch (const std::exception &e) {
        result.error_message = strip_control_prefix(e.what(), "control_remote_unregister");
    }
    return result;
}

RemoteBufferHandle WorkerManager::control_remote_malloc(int worker_id, size_t size) {
    WorkerThread *wt = get_worker_by_id(WorkerType::NEXT_LEVEL, worker_id);
    if (wt == nullptr) {
        throw std::runtime_error("control_remote_malloc: invalid worker_id " + std::to_string(worker_id));
    }
    return wt->control_remote_malloc(size);
}

void WorkerManager::control_remote_free(const RemoteBufferHandle &handle) {
    WorkerThread *wt = get_worker_by_id(WorkerType::NEXT_LEVEL, handle.worker_id);
    if (wt == nullptr) {
        throw std::runtime_error("control_remote_free: invalid worker_id " + std::to_string(handle.worker_id));
    }
    wt->control_remote_free(handle);
}

void WorkerManager::control_remote_copy_to(
    const RemoteBufferHandle &handle, uint64_t offset, const void *src, size_t size
) {
    WorkerThread *wt = get_worker_by_id(WorkerType::NEXT_LEVEL, handle.worker_id);
    if (wt == nullptr) {
        throw std::runtime_error("control_remote_copy_to: invalid worker_id " + std::to_string(handle.worker_id));
    }
    wt->control_remote_copy_to(handle, offset, src, size);
}

void WorkerManager::control_remote_copy_from(
    void *dst, const RemoteBufferHandle &handle, uint64_t offset, size_t size
) {
    WorkerThread *wt = get_worker_by_id(WorkerType::NEXT_LEVEL, handle.worker_id);
    if (wt == nullptr) {
        throw std::runtime_error("control_remote_copy_from: invalid worker_id " + std::to_string(handle.worker_id));
    }
    wt->control_remote_copy_from(dst, handle, offset, size);
}

RemoteBufferExport WorkerManager::control_remote_export(
    const RemoteBufferHandle &handle, uint64_t offset, uint64_t size, uint32_t access_flags,
    const std::string &transport_profile
) {
    WorkerThread *wt = get_worker_by_id(WorkerType::NEXT_LEVEL, handle.owner_worker_id);
    if (wt == nullptr) {
        throw std::runtime_error(
            "control_remote_export: invalid owner worker_id " + std::to_string(handle.owner_worker_id)
        );
    }
    return wt->control_remote_export(handle, offset, size, access_flags, transport_profile);
}

RemoteBufferHandle WorkerManager::control_remote_import(
    int32_t importer_worker_id, const RemoteBufferExport &export_desc, uint32_t requested_access_flags
) {
    WorkerThread *wt = get_worker_by_id(WorkerType::NEXT_LEVEL, importer_worker_id);
    if (wt == nullptr) {
        throw std::runtime_error("control_remote_import: invalid worker_id " + std::to_string(importer_worker_id));
    }
    return wt->control_remote_import(importer_worker_id, export_desc, requested_access_flags);
}

void WorkerManager::control_remote_release_import(const RemoteBufferHandle &handle) {
    WorkerThread *wt = get_worker_by_id(WorkerType::NEXT_LEVEL, handle.worker_id);
    if (wt == nullptr) {
        throw std::runtime_error(
            "control_remote_release_import: invalid worker_id " + std::to_string(handle.worker_id)
        );
    }
    wt->control_remote_release_import(handle);
}

std::vector<uint8_t> WorkerManager::control_remote_resource(
    int worker_id, remote_l3::ControlName control_name, const std::vector<uint8_t> &command_bytes
) {
    WorkerThread *wt = get_worker_by_id(WorkerType::NEXT_LEVEL, worker_id);
    if (wt == nullptr) {
        throw std::runtime_error("control_remote_resource: invalid worker_id " + std::to_string(worker_id));
    }
    switch (control_name) {
    case remote_l3::ControlName::COMM_INIT:
    case remote_l3::ControlName::ALLOC_DOMAIN:
    case remote_l3::ControlName::RELEASE_DOMAIN:
    case remote_l3::ControlName::COPY_TO_DOMAIN:
    case remote_l3::ControlName::COPY_FROM_DOMAIN:
    case remote_l3::ControlName::ALLOC_CHIP_BUFFER:
    case remote_l3::ControlName::INIT_CHIP_COMM:
    case remote_l3::ControlName::ALLOC_CHIP_DOMAIN:
    case remote_l3::ControlName::CHIP_CCU_CONTROL:
    case remote_l3::ControlName::DELEGATED_REGION:
    case remote_l3::ControlName::HOST_MAP_CONTROL:
    case remote_l3::ControlName::VMM_CHIP_LEASE:
    case remote_l3::ControlName::CHIP_FIXED_WINDOW:
    case remote_l3::ControlName::RELEASE_CHIP_DOMAIN:
        return wt->control_remote_resource(control_name, command_bytes);
    default:
        throw std::runtime_error("control_remote_resource: control name is not a resource operation");
    }
}
