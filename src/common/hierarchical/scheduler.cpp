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

#include "scheduler.h"

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "common/host_span_names.h"
#include "common/host_span_scope.h"
#include "ring.h"
#include "types.h"
#include "worker_manager.h"

namespace {

bool is_failure(EndpointOutcome outcome) {
    return outcome == EndpointOutcome::TASK_FAILURE || outcome == EndpointOutcome::ENDPOINT_FAILURE;
}

bool depends_on_preceding_group(const TaskSlotState &s) {
    return s.queued_after != INVALID_SLOT &&
           std::find(s.fanin_producers.begin(), s.fanin_producers.end(), s.queued_after) != s.fanin_producers.end();
}

bool is_terminal_group_state(GroupMemberState state) {
    return state == GroupMemberState::SUCCESS || state == GroupMemberState::FAILED ||
           state == GroupMemberState::SKIPPED;
}

struct PreparedGroupVectors {
    std::vector<GroupMemberState> member_states;
    std::vector<EndpointOutcome> member_outcomes;
    int32_t terminal_count{0};

    bool replaces_existing() const noexcept { return !member_states.empty(); }
};

PreparedGroupVectors
prepare_group_vectors_locked(const TaskSlotState &state, int32_t group_size, GroupMemberState initial_member_state) {
    const size_t size = static_cast<size_t>(group_size);
    if (state.group_member_states.size() == size && state.group_member_outcomes.size() == size) return {};

    // Prepare both allocations before changing either shared vector. Dispatch
    // does this while the slot is still READY, so even a second-allocation
    // failure leaves cancellation free to claim and reclaim the slot. A
    // completion-side invariant repair also preserves live/terminal members;
    // resetting them could consume a failed group while a peer still runs.
    PreparedGroupVectors prepared;
    prepared.member_states.assign(size, initial_member_state);
    prepared.member_outcomes.assign(size, EndpointOutcome::SKIPPED);
    std::copy_n(
        state.group_member_states.begin(), std::min(size, state.group_member_states.size()),
        prepared.member_states.begin()
    );
    std::copy_n(
        state.group_member_outcomes.begin(), std::min(size, state.group_member_outcomes.size()),
        prepared.member_outcomes.begin()
    );
    prepared.terminal_count = static_cast<int32_t>(
        std::count_if(prepared.member_states.begin(), prepared.member_states.end(), is_terminal_group_state)
    );
    return prepared;
}

PreparedGroupVectors
prepare_group_vectors(TaskSlotState &state, int32_t group_size, GroupMemberState initial_member_state) {
    std::lock_guard<std::mutex> lk(state.group_mu);
    return prepare_group_vectors_locked(state, group_size, initial_member_state);
}

void commit_group_vectors_locked(TaskSlotState &state, PreparedGroupVectors &prepared) noexcept {
    if (!prepared.replaces_existing()) return;
    state.group_member_states.swap(prepared.member_states);
    state.group_member_outcomes.swap(prepared.member_outcomes);
    state.group_terminal_count.store(prepared.terminal_count, std::memory_order_relaxed);
}

void reset_group_state_locked(TaskSlotState &state, GroupMemberState initial_member_state) noexcept {
    // Exact-sized storage is prepared while BUILDING and defensively repaired
    // before the dispatch claim. Everything after READY -> RUNNING is now a
    // no-allocation commit.
    std::fill(state.group_member_states.begin(), state.group_member_states.end(), initial_member_state);
    std::fill(state.group_member_outcomes.begin(), state.group_member_outcomes.end(), EndpointOutcome::SKIPPED);
    state.group_terminal_count.store(0, std::memory_order_relaxed);
    state.pending_host_prepares = 0;
    state.retained_stage_bytes = 0;
    state.group_failed = false;
    state.group_first_failure_index = -1;
    state.group_first_failure_message.clear();
}

}  // namespace

// =============================================================================
// Scheduler
// =============================================================================

void Scheduler::start(const Config &cfg) {
    if (cfg.ring == nullptr || cfg.ready_sub_queue == nullptr || cfg.ready_next_level_queues == nullptr ||
        cfg.manager == nullptr || !cfg.enqueue_ready_cb)
        throw std::invalid_argument("Scheduler::start: null config fields");
    if (cfg.reservation_stall_warn_after < std::chrono::milliseconds::zero()) {
        throw std::invalid_argument("Scheduler::start: negative reservation stall warning interval");
    }
    cfg_ = cfg;

    {
        // run()'s observed generation restarts at zero, so any advance here
        // arms the first round.
        std::lock_guard<std::mutex> lk(completion_mu_);
        accepting_commands_ = true;
        ++wake_generation_;
    }
    dispatch_round_count_.store(0, std::memory_order_relaxed);
    reservation_stall_episode_.reset();
    dispatch_mode_.store(DispatchMode::RUNNING, std::memory_order_relaxed);
    running_.store(true, std::memory_order_release);
    sched_thread_ = std::thread(&Scheduler::run, this);
}

void Scheduler::stop_dispatch_for_close() {
    // Finish any queue-to-endpoint handoff. Keep progressing existing work
    // and control replies until the owner has recovered child Host mappings.
    std::lock_guard<std::mutex> lk(loop_mu_);
    stop_dispatch_from_progress();
}

void Scheduler::stop_dispatch_from_progress() {
    auto expected = DispatchMode::RUNNING;
    dispatch_mode_.compare_exchange_strong(expected, DispatchMode::CONTROL_ONLY, std::memory_order_release);
}

void Scheduler::request_stop() {
    dispatch_mode_.store(DispatchMode::STOPPING, std::memory_order_release);
    if (running_.load(std::memory_order_acquire)) cfg_.manager->stop_workers();
    {
        std::lock_guard<std::mutex> lk(completion_mu_);
        ++wake_generation_;
    }
    completion_cv_.notify_all();
}

void Scheduler::stop() {
    request_stop();

    if (sched_thread_.joinable()) sched_thread_.join();

    running_.store(false, std::memory_order_release);
}

// =============================================================================
// Endpoint completion callback
// =============================================================================

bool Scheduler::on_scheduler_thread() const noexcept {
    return scheduler_id_.load(std::memory_order_relaxed) == std::this_thread::get_id();
}

void Scheduler::worker_done(WorkerCompletion completion) {
    if (!on_scheduler_thread() && running()) {
        post_completion(std::move(completion), CompletionKind::MEMBER);
        return;
    }
    // A synchronous rejection must stop publication of the remaining members.
    finish_member(std::move(completion));
}

void Scheduler::finish_member(WorkerCompletion completion) {
    TaskSlotState &s = *cfg_.ring->slot_state(completion.task_slot);
    bool failure_reported = is_failure(completion.outcome);
    // A failed mailbox frame can precede peer-coordinated CCU teardown.
    // Preserve each affected source before the Group folds member outcomes.
    if (!s.input_packs.empty()) {
        const auto member = static_cast<size_t>(completion.group_index);
        if (member >= s.input_packs.size()) {
            for (const auto &lease : s.input_packs)
                if (lease) lease->quarantined.store(true, std::memory_order_release);
        } else if (failure_reported || completion.execution_unconfirmed) {
            const auto &lease = s.input_packs[member];
            if (lease) lease->quarantined.store(true, std::memory_order_release);
        }
    }
    // A consumed slot retains its failure reason for late dependency registration.
    if (failure_reported && completion.error_message.empty()) completion.error_message = "worker task failed";
    if (failure_reported && cfg_.on_task_failed_cb) {
        cfg_.on_task_failed_cb(completion.task_slot, completion.error_message);
    }
    if (failure_reported) cfg_.manager->request_peer_cancel(s.run_id);

    // A failure can invalidate consumers before the last member returns.
    if (s.is_group()) {
        WorkerCompletion terminal = completion;
        {
            std::unique_lock<std::mutex> lk(s.group_mu);
            const int32_t group_size = s.group_size();
            PreparedGroupVectors prepared =
                prepare_group_vectors_locked(s, group_size, GroupMemberState::NOT_DISPATCHED);
            commit_group_vectors_locked(s, prepared);
            bool invalid_group_index = completion.group_index < 0 || completion.group_index >= group_size;
            if (invalid_group_index) {
                terminal.outcome = EndpointOutcome::ENDPOINT_FAILURE;
                terminal.error_message = "Scheduler::worker_done: group_index " +
                                         std::to_string(completion.group_index) + " out of range for group_size " +
                                         std::to_string(group_size);
            }

            int32_t index = invalid_group_index ? -1 : terminal.group_index;
            if (index >= 0 && index < group_size) {
                GroupMemberState &member_state = s.group_member_states[static_cast<size_t>(index)];
                if (is_terminal_group_state(member_state)) {
                    lk.unlock();
                    notify_ready();
                    return;
                }

                if (terminal.outcome == EndpointOutcome::SUCCESS) {
                    member_state = GroupMemberState::SUCCESS;
                } else {
                    member_state = GroupMemberState::FAILED;
                    s.record_group_failure_locked(index, std::move(terminal.error_message));
                }
                s.retained_stage_bytes += terminal.retained_stage_bytes;
                s.group_member_outcomes[static_cast<size_t>(index)] = terminal.outcome;
                s.group_terminal_count.fetch_add(1, std::memory_order_acq_rel);
            } else {
                s.record_group_failure_locked(-1, std::move(terminal.error_message));
            }

            if (s.group_failed) {
                for (int32_t i = 0; i < group_size; ++i) {
                    GroupMemberState &member_state = s.group_member_states[static_cast<size_t>(i)];
                    if (is_terminal_group_state(member_state)) continue;
                    if (!invalid_group_index && member_state != GroupMemberState::NOT_DISPATCHED) continue;
                    member_state = GroupMemberState::SKIPPED;
                    s.group_member_outcomes[static_cast<size_t>(i)] = EndpointOutcome::SKIPPED;
                    s.group_terminal_count.fetch_add(1, std::memory_order_acq_rel);
                }
            }

            if (s.group_terminal_count.load(std::memory_order_acquire) < group_size) {
                if (failure_reported && index == s.group_first_failure_index) {
                    post_completion(std::move(completion), CompletionKind::FAILURE);
                    return;
                }
                lk.unlock();
                notify_ready();
                return;
            }

            terminal.retained_stage_bytes = s.retained_stage_bytes;
            if (s.group_failed) {
                int32_t failure_index = s.group_first_failure_index;
                terminal.group_index = failure_index;
                terminal.outcome = EndpointOutcome::TASK_FAILURE;
                if (failure_index >= 0 && failure_index < group_size) {
                    EndpointOutcome member_outcome = s.group_member_outcomes[static_cast<size_t>(failure_index)];
                    if (is_failure(member_outcome)) terminal.outcome = member_outcome;
                }
                terminal.error_message = s.group_first_failure_message;
            } else {
                terminal.outcome = EndpointOutcome::SUCCESS;
                terminal.error_message.clear();
            }
        }
        completion = std::move(terminal);
    }

    const auto bytes = s.remote_sidecar_for(0).stage_bytes;
    if (bytes) {
        const size_t retained = completion.retained_stage_bytes;
        if (retained) retained_stage_bytes_.fetch_add(retained);
        staged_bytes_.fetch_sub(bytes - retained);
    }
    if (!failure_reported && is_failure(completion.outcome)) {
        if (cfg_.on_task_failed_cb) cfg_.on_task_failed_cb(completion.task_slot, completion.error_message);
        cfg_.manager->request_peer_cancel(s.run_id);
    }

    post_completion(std::move(completion), CompletionKind::TERMINAL);
}

void Scheduler::post_completion(WorkerCompletion result, CompletionKind kind) {
    {
        std::lock_guard<std::mutex> lk(completion_mu_);
        completion_queue_.push({std::move(result), kind});
    }
    completion_cv_.notify_one();
}

uint64_t Scheduler::drain_completions() {
    uint64_t drained = 0;
    for (;;) {
        CompletionEvent event;
        {
            std::lock_guard<std::mutex> lk(completion_mu_);
            if (completion_queue_.empty()) return drained;
            event = std::move(completion_queue_.front());
            completion_queue_.pop();
        }
        switch (event.kind) {
        case CompletionKind::MEMBER:
            finish_member(std::move(event.result));
            break;
        case CompletionKind::FAILURE:
            poison_task(event.result.task_slot, event.result.error_message);
            break;
        case CompletionKind::TERMINAL:
            on_task_complete(event.result);
            break;
        }
        ++drained;
    }
}

void Scheduler::post(std::function<void()> command) {
    {
        std::lock_guard<std::mutex> lk(completion_mu_);
        if (!accepting_commands_) throw std::logic_error("Scheduler: command after shutdown");
        commands_.push_back(std::move(command));
    }
    completion_cv_.notify_one();
}

void Scheduler::invoke(std::function<void()> command) {
    if (on_scheduler_thread() || !running()) return command();
    auto task = std::make_shared<std::packaged_task<void()>>(std::move(command));
    auto reply = task->get_future();
    post([task] {
        (*task)();
    });
    reply.get();
}

void Scheduler::notify_ready() {
    {
        std::lock_guard<std::mutex> lk(completion_mu_);
        ++wake_generation_;
    }
    completion_cv_.notify_one();
}

// =============================================================================
// Scheduler loop
// =============================================================================

void Scheduler::run() {
    scheduler_id_.store(std::this_thread::get_id(), std::memory_order_relaxed);
    if (cfg_.transport_progress) cfg_.transport_progress->scheduler_started();
    uint64_t observed_wake_generation = 0;
    std::deque<std::function<void()>> local;
#if SIMPLER_HOST_STRACE
    // Empty iterations while workers are busy carry forward to the next work span.
    uint64_t spins = 0;
#endif
    while (true) {
        bool wake_advanced = false;
        {
            std::unique_lock<std::mutex> lk(completion_mu_);
            auto ready = [this, &observed_wake_generation] {
                return !commands_.empty() || !completion_queue_.empty() || wake_generation_ != observed_wake_generation;
            };
            if (!cfg_.manager->any_busy()) {
                auto stall_deadline = reservation_stall_deadline();
                if (cfg_.transport_progress) {
                    // Local readiness wakes the CV directly. An idle MPI peer has no local wake source.
                    const auto mpi_deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(100);
                    if (!stall_deadline || mpi_deadline < *stall_deadline) stall_deadline = mpi_deadline;
                }
                if (stall_deadline.has_value()) {
                    completion_cv_.wait_until(lk, *stall_deadline, ready);
                } else {
                    completion_cv_.wait(lk, ready);
                }
            }
            wake_advanced = wake_generation_ != observed_wake_generation;
            observed_wake_generation = wake_generation_;
            local.swap(commands_);
        }

#if SIMPLER_HOST_STRACE
        // Loop time includes endpoint progress and the wait for loop_mu_.
        const bool trace_loop = simpler::host_trace::enabled();
        const int64_t loop_start_ns = trace_loop ? simpler::host_trace::now_ns() : 0;
        const uint64_t dispatched_before = dispatched_total_.load(std::memory_order_relaxed);
#endif

        if (cfg_.transport_progress) cfg_.transport_progress->poll();

        // Serialize endpoint handoff with shutdown. The builder never takes this lock.
        std::unique_lock<std::mutex> loop_lk(loop_mu_);

        // Handing off ACTIVATE returns a staging slot after the previous
        // completion wake. Recheck nested credit on that transition as well.
        bool sub_changed = false;
        const bool endpoint_changed = cfg_.manager->progress(&sub_changed);

#if SIMPLER_HOST_STRACE
        const int64_t drain_start_ns = trace_loop ? simpler::host_trace::now_ns() : 0;
#endif
        const auto drained = drain_completions();
#if SIMPLER_HOST_STRACE
        const int64_t drain_end_ns = trace_loop ? simpler::host_trace::now_ns() : 0;
        const auto command_count = local.size();
#endif
        // No completion traversal has borrowed a slot at this boundary.
        const bool submitted = !local.empty();
        for (auto &command : local)
            command();
        local.clear();

#if SIMPLER_HOST_STRACE
        const int64_t command_end_ns = trace_loop && submitted ? simpler::host_trace::now_ns() : drain_end_ns;
#endif

        // Dispatch ready tasks. Once teardown publishes stop, the
        // existing endpoint-owned work drains but no new slot enters a worker.
        if (dispatch_mode_.load(std::memory_order_acquire) == DispatchMode::RUNNING) {
            dispatch_ready(
                wake_advanced || submitted || drained != 0 ||
                ((cfg_.nested_depth_cb || cfg_.independent_subtrees_cb) && endpoint_changed)
            );
        } else {
            cfg_.manager->release_all_active_cohorts();
        }

#if SIMPLER_HOST_STRACE
        const uint64_t dispatched = dispatched_total_.load(std::memory_order_relaxed) - dispatched_before;
        if (!endpoint_changed && !sub_changed && drained == 0 && !submitted && dispatched == 0) {
            spins++;
        } else {
            if (trace_loop) {
                const int64_t loop_end_ns = simpler::host_trace::now_ns();
                const std::string loop_attrs =
                    "role=scheduler drained=" + std::to_string(drained) + " commands=" + std::to_string(command_count) +
                    " dispatched=" + std::to_string(dispatched) +
                    " drain_ns=" + std::to_string(drain_end_ns - drain_start_ns) +
                    " command_ns=" + std::to_string(command_end_ns - drain_end_ns) +
                    " dispatch_ns=" + std::to_string(loop_end_ns - command_end_ns) + " spins=" + std::to_string(spins) +
                    " progress=" + std::to_string(endpoint_changed || sub_changed) + " hz=L" +
                    std::to_string(simpler::host_trace::worker_level()) + "_Worker hn=Scheduler";
                simpler::host_trace::emit(
                    simpler::host_trace::host_span_name(simpler::host_trace::HostSpan::SchedulerLoop), 0, 0, 0,
                    loop_start_ns, loop_end_ns - loop_start_ns, loop_attrs.c_str()
                );
                if (simpler_host_trace_detail_enabled()) {
                    using namespace simpler::host_trace;
                    auto phase = [](HostSpan name, int64_t start, int64_t end) {
                        if (end > start) emit(host_span_name(name), 0, 0, 1, start, end - start, "");
                    };
                    phase(HostSpan::EndpointProgress, loop_start_ns, drain_start_ns);
                    phase(HostSpan::Drain, drain_start_ns, drain_end_ns);
                    phase(HostSpan::Commands, drain_end_ns, command_end_ns);
                    phase(HostSpan::DispatchPass, command_end_ns, loop_end_ns);
                }
            }
            spins = 0;
        }
#endif

        // Exit when stop requested and all workers idle
        if (dispatch_mode_.load(std::memory_order_acquire) == DispatchMode::STOPPING) {
            if (!cfg_.manager->any_busy()) {
                drain_completions();
                std::lock_guard<std::mutex> lk(completion_mu_);
                if (commands_.empty() && completion_queue_.empty()) {
                    accepting_commands_ = false;
                    break;
                }
            }
        }
        loop_lk.unlock();
        if (cfg_.transport_progress) cfg_.transport_progress->post();
    }
    if (cfg_.transport_progress) cfg_.transport_progress->scheduler_stopped();
    scheduler_id_.store(std::thread::id{}, std::memory_order_relaxed);
}

// =============================================================================
// on_task_complete / try_consume
// =============================================================================

void Scheduler::release_fanin(TaskSlot consumer, TaskSlotState &next) {
    next.fanin_released.fetch_add(1, std::memory_order_acq_rel);
    if (try_mark_ready(next)) cfg_.enqueue_ready_cb(consumer);
}

void Scheduler::on_task_complete(const WorkerCompletion &completion) {
    TaskSlot slot = completion.task_slot;
    TaskSlotState &s = *cfg_.ring->slot_state(slot);
    bool failed = is_failure(completion.outcome);

    // All members have returned. The pool retains quarantined ranges independently
    // of task references, even if delivery of the result waits for a predecessor.
    s.input_packs.clear();

    // Device FIFO ordering is sufficient to start work. A successful result
    // also needs the retained producer's final status, even after physical END.
    if (!failed && depends_on_preceding_group(s)) {
        auto &producer = *cfg_.ring->slot_state(s.queued_after);
        if (producer.state.load(std::memory_order_acquire) == TaskState::RUNNING) {
            producer.delivered_consumer = slot;
            return;
        }
    }

    // The Scheduler owns the complete edge list until this traversal
    // finishes. A later submit observes the outcome directly.
    auto consumers = std::move(s.fanout_consumers);
    const auto &producers = s.fanin_producers;
    if (failed && s.failure_message.empty()) s.failure_message = completion.error_message;
    failed = failed || !s.failure_message.empty();
    s.state.store(failed ? TaskState::FAILED : TaskState::COMPLETED, std::memory_order_release);
    if (s.completion) {
        if (failed) s.completion->fail(s.failure_message);
        else s.completion->succeed();
    }
    for (TaskSlot consumer : consumers) {
        if (failed) {
            poison_task(consumer, s.failure_message);
            continue;
        }
        // A Device edge was already satisfied at dispatch. Completion must
        // never supply a second credit for a different dependency.
        auto &next = *cfg_.ring->slot_state(consumer);
        if (next.queued_after != slot) release_fanin(consumer, next);
    }

    if (s.delivered_consumer != INVALID_SLOT) {
        post_completion({s.delivered_consumer, 0, EndpointOutcome::SUCCESS, {}}, CompletionKind::TERMINAL);
    }
    try_consume(slot);

    // Deferred release: release one fanout ref on each producer this task consumed.
    for (TaskSlot prod : producers) {
        try_consume(prod);
    }
}

void Scheduler::poison_task(TaskSlot slot, const std::string &root_message) {
    TaskSlotState &s = *cfg_.ring->slot_state(slot);
    std::optional<TaskState> claimed = claim_task_failure(s, root_message);
    // Not claimable: RUNNING or COMPLETED is owned by the device until its own
    // completion arrives, and FAILED/CONSUMED/FREE is already someone else's.
    // Cancellation is the only contender allowed to take over an existing
    // debt, because it runs after graph submission has closed and therefore
    // knows a BUILDING slot no longer has a submitting owner.
    if (!claimed.has_value()) {
        // A partially failed Group or an already published consumer keeps
        // its resources until delivery. Reject its output immediately,
        // including for any later consumer registration.
        if (s.state.load(std::memory_order_acquire) != TaskState::RUNNING || !s.failure_message.empty()) return;
        s.failure_message = root_message.empty() ? "device producer failed" : root_message;
        for (TaskSlot child : s.fanout_consumers)
            poison_task(child, root_message);
        return;
    }
    // A failed registration leaves partial edges for the cancellation sweep.
    if (*claimed == TaskState::BUILDING) return;
    mark_group_members_skipped(s, root_message);
    const auto &consumers = s.fanout_consumers;
    const auto &producers = s.fanin_producers;
    for (TaskSlot consumer : consumers) {
        poison_task(consumer, root_message);
    }

    // All fallible preparation, including recursive poison, finishes before
    // any non-repeatable release. This claimant owns the propagation
    // exclusively; cancellation does not take over scheduler-owned debt.
    try_consume(slot);
    for (TaskSlot prod : producers) {
        try_consume(prod);
    }
}

void Scheduler::try_consume(TaskSlot slot) {
    TaskSlotState &s = *cfg_.ring->slot_state(slot);
    int32_t released = s.fanout_released.fetch_add(1, std::memory_order_acq_rel) + 1;
    const int32_t total = s.fanout_total;
    if (released >= total + 1) {
        TaskState state = s.state.load(std::memory_order_acquire);
        if (state == TaskState::COMPLETED || state == TaskState::FAILED) {
            if (cfg_.on_consumed_cb) cfg_.on_consumed_cb(slot);
        }
    }
}

// =============================================================================
// Dispatch — delegates to WorkerManager
// =============================================================================

// The NEXT_LEVEL worker-id set is fixed by Worker::init() (NextLevelReadyQueues
// is reset once, before scheduling starts) and every queued/targeted worker id
// is validated in Orchestrator::submit_impl. The endpoint lane resolves expected
// lane/capacity/stopping rejections through exactly one complete_unpublished
// call, under the same non-throwing completion-callback contract as ordinary
// endpoint completion.
void Scheduler::dispatch_ready(bool scan_preparable) {
    dispatch_round_count_.fetch_add(1, std::memory_order_relaxed);
    std::optional<RunId> run_snapshot;
    if (cfg_.active_run_cb) {
        RunId active_run = cfg_.active_run_cb();
        if (active_run == INVALID_RUN_ID) {
            if (scan_preparable) dispatch_preparable_next_level();
            return;
        }
        run_snapshot = active_run;
        cfg_.manager->activate_prepared_run(active_run);
    }

    // The ordinary pass keeps a single head snapshot, including all Group reservations.
    NextLevelGroupDispatchResult last_group_result;
    bool group_arrived_between_phases = false;
    do {
        last_group_result = dispatch_next_level_group(run_snapshot);
        update_reservation_stall(last_group_result);
        if (cfg_.after_group_phase_cb) cfg_.after_group_phase_cb();
        group_arrived_between_phases = dispatch_next_level_singles(
            last_group_result.reserved_worker_ids, run_snapshot, last_group_result.blocked_group_slot == INVALID_SLOT
        );
    } while (group_arrived_between_phases);
    dispatch_sub_ready(run_snapshot);
    dispatch_targeted_sub_ready(run_snapshot);
    if (run_snapshot) release_active_cohort_if_ready(*run_snapshot, last_group_result);

    if (scan_preparable && run_snapshot && cfg_.independent_subtrees_cb) {
        for (RunId run : cfg_.independent_subtrees_cb(*run_snapshot)) {
            dispatch_next_level_singles({}, run, /*verify_group_barrier=*/false);
        }
    }

    // Publish the active run before staging successors: native endpoint FIFOs
    // order dispatch ids, and an inactive successor cannot lead its predecessor.
    // A busy endpoint keeps this loop spinning, so a full prepared-worker scan
    // is tied to existing scheduler state-change signals rather than every
    // iteration. Completions are included because they can make dependent
    // tasks READY while this thread drains the completion queue.
    if (scan_preparable) {
        // A nested L3 can have either a single graph with multiple calls
        // or two parent requests. Only the former stages by dispatch id.
        if (cfg_.nested_depth_cb && run_snapshot && cfg_.nested_depth_cb(*run_snapshot) > 1) {
            stage_nested_singles(*run_snapshot);
            if (cfg_.nested_depth_cb(*run_snapshot) > 1) cfg_.manager->authorize_staged_launch(*run_snapshot);
        } else {
            dispatch_preparable_next_level();
        }
    }

    // After staging, so a run staged in this very round can be authorized in
    // it rather than waiting for the next wake. Authorization does not move the
    // staged run out of its lane: the predecessor is still executing.
    if (cfg_.early_launch_runs_cb) {
        // Each authorization is independent and idempotent at the lane, so the
        // whole list is offered rather than only its head: a third run becomes
        // authorizable once the second's dispatches are accepted, and nothing
        // later re-announces that on its own.
        for (RunId early_launch : cfg_.early_launch_runs_cb()) {
            if (early_launch != INVALID_RUN_ID) (void)cfg_.manager->authorize_staged_launch(early_launch);
        }
    }
}

bool claim_for_dispatch(TaskSlotState &s) {
    TaskState expected = TaskState::READY;
    return s.state.compare_exchange_strong(
        expected, TaskState::RUNNING, std::memory_order_acq_rel, std::memory_order_acquire
    );
}

bool Scheduler::stage_budget_exhausted(size_t bytes) const {
    return bytes && retained_stage_bytes_.load() > RemoteTaskArgsSidecar::STAGE_BUDGET - bytes;
}

bool Scheduler::stage_budget_busy(size_t bytes) const {
    // Wait for live stages only. A request that cannot fit even after they
    // finish must be failed through the normal claimed-task completion path.
    return bytes && staged_bytes_.load() > RemoteTaskArgsSidecar::STAGE_BUDGET - bytes &&
           !stage_budget_exhausted(bytes);
}

void Scheduler::dispatch_claimed(WorkerThread *worker, WorkerDispatch dispatch, bool prepared, bool active_prepare) {
    if (dispatch.task_slot != INVALID_SLOT && retained_stage_bytes_.load() &&
        stage_budget_exhausted(cfg_.ring->slot_state(dispatch.task_slot)->remote_sidecar_for(0).stage_bytes)) {
        worker_done(
            WorkerCompletion{
                dispatch.task_slot, dispatch.group_index, EndpointOutcome::TASK_FAILURE,
                "Host staging budget held until Worker teardown"
            }
        );
        return;
    }
    dispatched_total_.fetch_add(1, std::memory_order_relaxed);
    // The endpoint lane owns publication failure through one terminal callback.
    // Retrying here after that callback starts can duplicate a partially
    // published completion. The callback contract is the same non-throwing
    // contract used by ordinary endpoint completions.
    std::string owned_error;
    if (prepared) {
        worker->dispatch_prepared(dispatch, &owned_error);
    } else if (active_prepare) {
        worker->dispatch_active_prepared(dispatch, &owned_error);
    } else {
        worker->dispatch(dispatch, &owned_error);
    }
    if (owned_error.empty() || (!prepared && worker->caps().kind != WorkerEndpointKind::LOCAL_MAILBOX)) return;
    auto &task = *cfg_.ring->slot_state(dispatch.task_slot);
    if (task.is_group() && task.worker_type == WorkerType::NEXT_LEVEL) {
        std::lock_guard<std::mutex> lk(task.group_mu);
        task.record_group_failure_locked(dispatch.group_index, std::move(owned_error));
    }
}

bool Scheduler::use_active_cohort_prepare(const std::optional<RunId> &run_snapshot, const WorkerThread *worker) const {
    if (!run_snapshot || *run_snapshot == INVALID_RUN_ID || worker == nullptr) return false;
    if (!worker->caps().supports_cohort_prepare || cfg_.manager->cohort_prepare_worker_count() < 2) return false;
    return !cfg_.manager->any_sub_busy() && cfg_.ready_sub_queue->empty(*run_snapshot);
}

void Scheduler::release_active_cohort_if_ready(RunId active_run, const NextLevelGroupDispatchResult &group_result) {
    if (active_run == INVALID_RUN_ID || cfg_.manager->cohort_prepare_worker_count() < 2) return;

    bool any_awaiting = false;
    bool all_awaiting_staged = true;
    bool force_release = cfg_.manager->any_sub_busy() || !cfg_.ready_sub_queue->empty(active_run);
    bool any_idle_has_queued_ready = false;

    for (int32_t worker_id : cfg_.ready_next_level_queues->worker_ids()) {
        WorkerThread *worker = cfg_.manager->get_worker_by_id(WorkerType::NEXT_LEVEL, worker_id);
        if (worker == nullptr) continue;
        if (!worker->caps().supports_cohort_prepare) {
            if (worker->busy()) force_release = true;
            continue;
        }
        const WorkerThread::ActiveCohortStatus status = worker->active_cohort_status();
        if (status.awaiting_activation && status.run_id == active_run) {
            any_awaiting = true;
            if (!status.staged) {
                all_awaiting_staged = false;
            } else if (status.disposition == MailboxPreparationDisposition::VALIDATED_ONLY) {
                force_release = true;
            }
        }
        if (!status.occupied) {
            const bool reserved =
                group_result.reserved_worker_ids.find(worker_id) != group_result.reserved_worker_ids.end();
            if (!reserved && !cfg_.ready_next_level_queues->single_empty(worker_id, active_run)) {
                any_idle_has_queued_ready = true;
            }
        }
    }
    if (!any_awaiting) return;
    if (force_release ||
        (all_awaiting_staged && (group_result.blocked_group_slot != INVALID_SLOT || !any_idle_has_queued_ready))) {
        (void)cfg_.manager->activate_active_cohort(active_run);
    }
}

void Scheduler::dispatch_preparable_next_level() {
    if (!cfg_.preparable_runs_cb) return;
    // Staging each nearer successor makes room to stage the one behind it.
    for (RunId run_id : cfg_.preparable_runs_cb()) {
        stage_preparable_run(run_id);
    }
    if (cfg_.preparation_ordered_run_cb) {
        const RunId ordered = cfg_.preparation_ordered_run_cb();
        if (ordered != INVALID_RUN_ID) cfg_.manager->authorize_preparation(ordered);
    }
    if (cfg_.held_enqueue_runs_cb) {
        for (RunId id : cfg_.held_enqueue_runs_cb())
            cfg_.manager->authorize_held_enqueue(id);
    }
}

bool Scheduler::can_stage_on_worker(RunId run_id, WorkerThread *worker, int32_t worker_id) const {
    // Tasks on the same worker share one pipeline lease per run.
    return worker->can_stage() && !worker->has_staged_run(run_id) &&
           (!cfg_.can_stage_run_on_worker_cb || cfg_.can_stage_run_on_worker_cb(run_id, worker_id));
}

void Scheduler::stage_nested_singles(RunId run_id) {
    // Limit each pass to one new frame per route so the parent keeps progressing.
    auto &queues = *cfg_.ready_next_level_queues;
    for (int32_t id : queues.worker_ids()) {
        TaskSlot slot;
        if (!queues.try_front_single(id, run_id, slot)) continue;
        const uint32_t depth = cfg_.nested_depth_cb(run_id);
        if (depth < 2 || !queues.groups_empty(run_id)) return;
        auto *worker = cfg_.manager->get_worker_by_id(WorkerType::NEXT_LEVEL, id);
        auto &state = *cfg_.ring->slot_state(slot);
        {
            if (state.state.load(std::memory_order_acquire) != TaskState::READY || state.run_id != run_id ||
                state.worker_type != WorkerType::NEXT_LEVEL || state.is_group() || state.target_worker_id(0) != id ||
                !worker || !worker->can_stage_in_run(state, depth))
                continue;
        }
        if (!queues.groups_empty(run_id) || !queues.pop_single_if_front(id, run_id, slot)) continue;
        if (cfg_.before_claim_cb) cfg_.before_claim_cb(slot);
        if (!claim_for_dispatch(state)) continue;
        dispatch_claimed(worker, WorkerDispatch{slot, 0}, /*prepared=*/true);
        if (!queues.single_empty(id, run_id)) notify_ready();
    }
}

void Scheduler::stage_preparable_run(RunId run_id) {
    if (run_id == INVALID_RUN_ID) return;
    // Keep a blocked group ahead of later work on its targets.
    if (!cfg_.ready_next_level_queues->groups_empty(run_id)) {
        dispatch_next_level_group(run_id, /*prepare_only=*/true);
        if (!cfg_.ready_next_level_queues->groups_empty(run_id)) return;
    }

    for (int32_t worker_id : cfg_.ready_next_level_queues->worker_ids()) {
        WorkerThread *worker = cfg_.manager->get_worker_by_id(WorkerType::NEXT_LEVEL, worker_id);
        if (worker == nullptr || cfg_.ready_next_level_queues->single_empty(worker_id, run_id)) continue;
        if (!can_stage_on_worker(run_id, worker, worker_id)) continue;
        TaskSlot slot;
        auto *queues = cfg_.ready_next_level_queues;
        if (!queues->try_front_single(worker_id, run_id, slot)) continue;
        if (!queues->groups_empty(run_id)) return;
        TaskSlotState &state = *cfg_.ring->slot_state(slot);
        if (state.state.load(std::memory_order_acquire) != TaskState::READY) {
            queues->pop_single_if_front(worker_id, run_id, slot);
            continue;
        }
        // A chunked head needs the active lane. Leave it in place so a later inline
        // task cannot take its preparation slot while this Run waits for promotion.
        if (state.run_id != run_id || state.worker_type != WorkerType::NEXT_LEVEL || state.is_group() ||
            state.target_worker_id(0) != worker_id || state.remote_sidecar_for(0).stage_bytes)
            continue;
        if (!queues->pop_single_if_front(worker_id, run_id, slot)) continue;
        if (cfg_.before_claim_cb) cfg_.before_claim_cb(slot);
        if (!claim_for_dispatch(state)) continue;
        dispatch_claimed(worker, WorkerDispatch{slot, 0}, /*prepared=*/true);
    }
}

void Scheduler::dispatch_sub_ready(const std::optional<RunId> &run_snapshot) {
    TaskSlot slot;
    while (run_snapshot ? cfg_.ready_sub_queue->try_pop(*run_snapshot, slot) : cfg_.ready_sub_queue->try_pop(slot)) {
        TaskSlotState &s = *cfg_.ring->slot_state(slot);
        if (s.state.load(std::memory_order_acquire) != TaskState::READY) continue;
        if (run_snapshot && s.run_id != *run_snapshot) {
            cfg_.enqueue_ready_cb(slot);
            return;
        }
        if (s.worker_type != WorkerType::SUB) {
            throw std::runtime_error("Scheduler::dispatch_sub_ready: misrouted task slot");
        }

        const int32_t group_size = s.group_size();
        std::vector<WorkerThread *> workers;
        workers.reserve(static_cast<size_t>(group_size));
        for (int32_t i = 0; i < group_size; ++i) {
            WorkerThread *worker = cfg_.manager->pick_idle_sub_excluding(workers);
            if (worker == nullptr) {
                // Through the same entry point as every other requeue: pushing
                // straight onto the queue skips the check that this run is
                // still live, and would rebuild a partition retire has erased.
                cfg_.enqueue_ready_cb(slot);
                return;
            }
            workers.push_back(worker);
        }

        if (s.is_group()) {
            // The expected path is allocation-free because submit prepared
            // exact-sized storage while BUILDING. Repair any violated invariant
            // into local storage while the slot is still cancellation-claimable.
            // Do not publish that storage unless this scheduler wins the claim:
            // cancellation may have marked the shared vectors terminal meanwhile.
            PreparedGroupVectors prepared = prepare_group_vectors(s, group_size, GroupMemberState::NOT_DISPATCHED);
            if (cfg_.before_claim_cb) cfg_.before_claim_cb(slot);
            {
                // Acquire the only fallible synchronization primitive before
                // publishing RUNNING; the commit after the claim only fills
                // existing storage and resets scalar metadata.
                std::lock_guard<std::mutex> lk(s.group_mu);
                if (!claim_for_dispatch(s)) continue;
                commit_group_vectors_locked(s, prepared);
                reset_group_state_locked(s, GroupMemberState::NOT_DISPATCHED);
            }
        } else {
            if (cfg_.before_claim_cb) cfg_.before_claim_cb(slot);
            if (!claim_for_dispatch(s)) continue;
        }
        for (int32_t i = 0; i < group_size; ++i) {
            if (s.is_group()) {
                std::lock_guard<std::mutex> lk(s.group_mu);
                GroupMemberState &member_state = s.group_member_states[static_cast<size_t>(i)];
                if (member_state != GroupMemberState::NOT_DISPATCHED || s.group_failed) continue;
                member_state = GroupMemberState::RUNNING;
            }
            dispatch_claimed(workers[static_cast<size_t>(i)], WorkerDispatch{slot, i}, /*prepared=*/false);
        }
    }
}

void Scheduler::dispatch_targeted_sub_ready(const std::optional<RunId> &run_snapshot) {
    auto *queues = cfg_.targeted_sub_queues;
    if (queues == nullptr) return;

    for (int32_t worker_id : queues->pending_worker_ids()) {
        WorkerThread *worker = cfg_.manager->get_worker_by_id(WorkerType::SUB, worker_id);
        TaskSlot slot;
        while (worker->idle() && queues->try_pop_single(worker_id, run_snapshot, slot)) {
            TaskSlotState &s = *cfg_.ring->slot_state(slot);
            if (s.state.load(std::memory_order_acquire) != TaskState::READY) continue;
            if (run_snapshot && s.run_id != *run_snapshot) {
                cfg_.enqueue_ready_cb(slot);
                break;
            }
            if (cfg_.before_claim_cb) cfg_.before_claim_cb(slot);
            if (!claim_for_dispatch(s)) continue;
            dispatch_claimed(worker, WorkerDispatch{slot, 0}, /*prepared=*/false);
        }
    }
}

Scheduler::NextLevelGroupDispatchResult
Scheduler::dispatch_next_level_group(const std::optional<RunId> &run_snapshot, bool prepare_only) {
    TaskSlot slot;
    while (run_snapshot ? cfg_.ready_next_level_queues->try_front_group(*run_snapshot, slot) :
                          cfg_.ready_next_level_queues->try_front_group(slot)) {
        TaskSlotState &s = *cfg_.ring->slot_state(slot);
        if (s.state.load(std::memory_order_acquire) != TaskState::READY) {
            cfg_.ready_next_level_queues->pop_group_if_front(run_snapshot, slot);
            continue;
        }
        if (run_snapshot && s.run_id != *run_snapshot) return {};
        if (s.worker_type != WorkerType::NEXT_LEVEL || !s.is_group()) {
            throw std::runtime_error("Scheduler::dispatch_next_level_group: misrouted task slot");
        }

        const int32_t group_size = s.group_size();
        NextLevelGroupDispatchResult result;
        result.blocked_group_slot = slot;
        if (prepare_only && s.remote_sidecar_for(0).stage_bytes) {
            return result;
        }
        std::vector<WorkerThread *> workers;
        workers.reserve(static_cast<size_t>(group_size));
        result.reserved_worker_ids.reserve(static_cast<size_t>(group_size));
        bool all_workers_idle = true;
        for (int32_t i = 0; i < group_size; ++i) {
            const int32_t worker_id = s.target_worker_id(i);
            WorkerThread *worker = cfg_.manager->get_worker_by_id(WorkerType::NEXT_LEVEL, worker_id);
            if (worker == nullptr) {
                throw std::runtime_error("Scheduler::dispatch_next_level_group: invalid target worker");
            }
            if (!result.reserved_worker_ids.insert(worker_id).second) {
                throw std::runtime_error("Scheduler::dispatch_next_level_group: duplicate target worker");
            }
            if (prepare_only) {
                const auto kind = worker->caps().kind;
                if ((kind != WorkerEndpointKind::LOCAL_MAILBOX && kind != WorkerEndpointKind::REMOTE_L2) ||
                    !can_stage_on_worker(s.run_id, worker, worker_id))
                    return result;
                if (s.remote_sidecar_for(0).prepare_host &&
                    !worker->group_host_ready(s.args(i), s.remote_sidecar_for(i)))
                    return result;
                workers.push_back(worker);
                continue;
            }
            // A free lane with no request frame behind it cannot carry this
            // member's publication, so it counts as busy here. Treating it as
            // idle would claim the whole group and fail the member that found
            // no transport.
            const bool worker_idle = worker->can_dispatch();
            if (!worker_idle) {
                all_workers_idle = false;
                result.busy_target_worker_ids.push_back(worker_id);
            }
            workers.push_back(worker);
        }
        const auto bytes = s.remote_sidecar_for(0).stage_bytes;
        const auto *prev = s.queued_after == INVALID_SLOT ? nullptr : cfg_.ring->slot_state(s.queued_after);
        // A partial failure can free a lane while its peers are still draining.
        // Only actual consumers inherit the error. Independent work keeps normal admission.
        const bool prior_failed = prev && prev->group_failed.load(std::memory_order_acquire);
        if (prior_failed && depends_on_preceding_group(s)) {
            if (!cfg_.ready_next_level_queues->pop_group_if_front(run_snapshot, slot)) return {};
            poison_task(slot, prev->group_first_failure_message);
            continue;
        }
        const bool ordered = !prepare_only && !all_workers_idle && prev && !prior_failed &&
                             std::all_of(workers.begin(), workers.end(), [&](const WorkerThread *worker) {
                                 return worker->can_queue_after(s.queued_after);
                             });
        if ((!all_workers_idle && !ordered) || stage_budget_busy(bytes)) {
            for (size_t i = 0; i < workers.size(); ++i) {
                TaskSlot single_head = INVALID_SLOT;
                const int32_t worker_id = s.target_worker_id(static_cast<int32_t>(i));
                if (std::find(result.busy_target_worker_ids.begin(), result.busy_target_worker_ids.end(), worker_id) !=
                    result.busy_target_worker_ids.end())
                    continue;
                const bool has_queued_single =
                    run_snapshot ?
                        cfg_.ready_next_level_queues->try_front_single(worker_id, *run_snapshot, single_head) :
                        cfg_.ready_next_level_queues->try_front_single(worker_id, single_head);
                if (!has_queued_single) continue;
                result.idle_queued_target_worker_ids.push_back(worker_id);
                result.idle_queued_single_head_slots.push_back(single_head);
            }
            return result;
        }

        // The head was observed before the worker checks above, so a run
        // cancelling in that window can consume the slot and erase its whole
        // partition. That is legal, and throwing here would end the process:
        // this runs on the scheduler thread, which has no handler.
        if (!cfg_.ready_next_level_queues->pop_group_if_front(run_snapshot, slot)) return {};

        PreparedGroupVectors prepared = prepare_group_vectors(s, group_size, GroupMemberState::RUNNING);
        if (cfg_.before_claim_cb) cfg_.before_claim_cb(slot);
        {
            std::lock_guard<std::mutex> lk(s.group_mu);
            if (!claim_for_dispatch(s)) continue;
            commit_group_vectors_locked(s, prepared);
            reset_group_state_locked(s, GroupMemberState::RUNNING);
            // Hold even an inline peer until all members have staged their inputs.
            if (bytes) staged_bytes_.fetch_add(bytes);
            // Chip orchestration can still reject a member during native preparation.
            // Keep this group barrier independent of the optional run-wide cohort:
            // a busy SubWorker can release that cohort before all chips have bound.
            const bool local_chips = group_size > 1 && std::all_of(workers.begin(), workers.end(), [](auto *worker) {
                                         return worker->caps().kind == WorkerEndpointKind::LOCAL_MAILBOX &&
                                                worker->caps().supports_cohort_prepare;
                                     });
            if (local_chips || (!prepare_only && s.remote_sidecar_for(0).prepare_host))
                s.pending_host_prepares = group_size;
        }
        bool cohort_group = !prepare_only && !ordered && group_size >= 2;
        for (int32_t i = 0; i < group_size && cohort_group; ++i) {
            cohort_group = use_active_cohort_prepare(run_snapshot, workers[static_cast<size_t>(i)]);
        }
        for (int32_t i = 0; i < group_size; ++i) {
            // A fast rank may have finished while its peers are still
            // running. Occupy its active lane before the singles phase.
            const bool staged = prepare_only || (ordered && !workers[i]->idle());
            dispatch_claimed(workers[i], WorkerDispatch{slot, i}, staged, /*active_prepare=*/cohort_group);
            if (!s.group_failed.load(std::memory_order_acquire)) continue;
            if (!prepare_only && !std::all_of(workers.begin(), workers.end(), [](const WorkerThread *worker) {
                    return worker->caps().kind == WorkerEndpointKind::LOCAL_MAILBOX;
                }))
                continue;

            // An endpoint that accepted the frame still owns its terminal event.
            // A synchronous rejection already notified peers through worker_done.
            bool endpoint_owned;
            {
                std::lock_guard<std::mutex> lk(s.group_mu);
                endpoint_owned = s.group_member_states[i] == GroupMemberState::RUNNING;
            }
            const auto &error = s.group_first_failure_message;
            if (endpoint_owned) {
                if (cfg_.on_task_failed_cb) cfg_.on_task_failed_cb(slot, error);
                cfg_.manager->request_peer_cancel(s.run_id);
            }
            for (int32_t j = i + 1; j < group_size; ++j)
                workers[j]->complete_unpublished(WorkerDispatch{slot, j}, error);
            break;
        }
        // Once this Group is out of the ready FIFO, its Device consumer
        // can join the FIFO. can_queue_after still checks every chip's ACCEPT.
        const auto consumer = s.dispatch_consumer;
        if (consumer != INVALID_SLOT && !s.group_failed.load(std::memory_order_acquire))
            release_fanin(consumer, *cfg_.ring->slot_state(consumer));
    }
    return {};
}

void Scheduler::update_reservation_stall(const NextLevelGroupDispatchResult &dispatch_result) {
    if (dispatch_result.blocked_group_slot == INVALID_SLOT || dispatch_result.idle_queued_target_worker_ids.empty()) {
        reservation_stall_episode_.reset();
        return;
    }

    const auto now = std::chrono::steady_clock::now();
    if (!reservation_stall_episode_.has_value() ||
        reservation_stall_episode_->group_slot != dispatch_result.blocked_group_slot) {
        reservation_stall_episode_ = ReservationStallEpisode{dispatch_result.blocked_group_slot, now, false};
    }

    ReservationStallEpisode &episode = *reservation_stall_episode_;
    if (episode.reported || now < episode.started_at + cfg_.reservation_stall_warn_after) return;

    if (cfg_.reservation_stall_sink != nullptr) {
        const ReservationStallDiagnostic diagnostic{
            dispatch_result.blocked_group_slot,
            dispatch_result.busy_target_worker_ids.data(),
            dispatch_result.busy_target_worker_ids.size(),
            dispatch_result.idle_queued_target_worker_ids.data(),
            dispatch_result.idle_queued_single_head_slots.data(),
            dispatch_result.idle_queued_target_worker_ids.size(),
        };
        cfg_.reservation_stall_sink(cfg_.reservation_stall_sink_context, diagnostic);
    }
    episode.reported = true;
}

std::optional<std::chrono::steady_clock::time_point> Scheduler::reservation_stall_deadline() const {
    if (!reservation_stall_episode_.has_value() || reservation_stall_episode_->reported) return std::nullopt;
    return reservation_stall_episode_->started_at + cfg_.reservation_stall_warn_after;
}

bool Scheduler::dispatch_next_level_singles(
    const std::unordered_set<int32_t> &reserved_worker_ids, const std::optional<RunId> &run_snapshot,
    bool verify_group_barrier
) {
    for (int32_t worker_id : cfg_.ready_next_level_queues->worker_ids()) {
        if (reserved_worker_ids.find(worker_id) != reserved_worker_ids.end()) continue;

        WorkerThread *worker = cfg_.manager->get_worker_by_id(WorkerType::NEXT_LEVEL, worker_id);
        if (worker == nullptr) {
            throw std::runtime_error(
                "Scheduler::dispatch_next_level_singles: unknown worker id " + std::to_string(worker_id)
            );
        }
        // Lane and transport together: a task is claimed only against a worker
        // that can publish it. The frames come back as the child acknowledges
        // them, so a worker skipped here is asked again next round.
        if (!worker->can_dispatch()) continue;

        TaskSlot slot;
        auto *queues = cfg_.ready_next_level_queues;
        while (run_snapshot ? queues->try_front_single(worker_id, *run_snapshot, slot) :
                              queues->try_front_single(worker_id, slot)) {
            TaskSlotState &s = *cfg_.ring->slot_state(slot);
            if (s.state.load(std::memory_order_acquire) != TaskState::READY) {
                queues->pop_single_if_front(worker_id, run_snapshot, slot);
                continue;
            }
            if (run_snapshot && s.run_id != *run_snapshot) break;
            if (verify_group_barrier && (run_snapshot ? !queues->groups_empty(*run_snapshot) : !queues->groups_empty()))
                return true;
            if (s.worker_type != WorkerType::NEXT_LEVEL || s.is_group() || s.target_worker_id(0) != worker_id) {
                throw std::runtime_error("Scheduler::dispatch_next_level_singles: misrouted task slot");
            }
            const auto bytes = s.remote_sidecar_for(0).stage_bytes;
            if (stage_budget_busy(bytes) || !queues->pop_single_if_front(worker_id, run_snapshot, slot)) break;
            if (cfg_.before_claim_cb) cfg_.before_claim_cb(slot);
            if (!claim_for_dispatch(s)) continue;
            if (bytes) staged_bytes_.fetch_add(bytes);
            dispatch_claimed(
                worker, WorkerDispatch{slot, 0}, /*prepared=*/false,
                /*active_prepare=*/use_active_cohort_prepare(run_snapshot, worker)
            );
            break;
        }
    }
    return false;
}
