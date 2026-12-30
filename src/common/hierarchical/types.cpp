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

#include "types.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "common/host_span_names.h"
#include "common/host_span_scope.h"
#include "common/module_thread_value.h"

TaskSlot RunState::record_chip_submission(TaskSlot slot, const std::vector<int32_t> &targets) {
    TaskSlot common = INVALID_SLOT;
    for (size_t i = 0; i < targets.size(); ++i) {
        auto it = last_task_by_chip.try_emplace(targets[i], INVALID_SLOT).first;
        const TaskSlot previous = std::exchange(it->second, slot);
        if (i == 0) common = previous;
        else if (previous != common) common = INVALID_SLOT;
    }
    return common;
}

// =============================================================================
// TaskSlotState
// =============================================================================

void TaskSlotState::reset() {
    state.store(TaskState::FREE, std::memory_order_relaxed);
    run_id = INVALID_RUN_ID;
    pipeline_lease = PipelineSlotLease{};
    pending_ends = 0;
    ended_members.clear();
    queued_after = INVALID_SLOT;
    delivered_consumer = INVALID_SLOT;
    fanin_count.store(0, std::memory_order_relaxed);
    fanin_released.store(0, std::memory_order_relaxed);
    failure_propagation_pending.store(false, std::memory_order_relaxed);
    fanout_consumers.clear();
    dispatch_consumer = INVALID_SLOT;
    fanout_total = 0;
    fanout_released.store(0, std::memory_order_relaxed);
    output_keys.clear();
    fanin_producers.clear();
    failure_message.clear();
    completion.reset();
    worker_type = WorkerType::NEXT_LEVEL;
    callable = CallableIdentity{};
    config = CallConfig{};
    group_payload.reset();
    input_packs.clear();
    task_args.clear();
    task_args_list.clear();
    is_group_ = false;
    remote_sidecar.clear();
    remote_sidecars.clear();
    target_worker_ids.clear();
    // ring_idx / ring_slot_idx are deliberately NOT cleared here: Ring
    // stamps them at alloc() before the Orchestrator ever calls reset(),
    // and Ring::release() needs to read them for the FIFO advance. The
    // fields are rewritten on every alloc, so stale values never escape.
    {
        std::lock_guard<std::mutex> lk(group_mu);
        group_member_states.clear();
        group_member_outcomes.clear();
        group_failed = false;
        group_first_failure_index = -1;
        group_first_failure_message.clear();
    }
    pending_host_prepares = 0;
    group_terminal_count.store(0, std::memory_order_relaxed);
}

namespace {

// A thread ID can be reused while a task is still pending. Give each submitting
// thread a module-local number and reserve zero for condition-variable waits.
simpler::ModuleThreadValue<uint64_t> submitter_token;

uint64_t current_submitter_token() noexcept {
    if (const auto token = submitter_token.get()) return token;
    static std::atomic<uint64_t> next{1};
    auto token = next.load(std::memory_order_relaxed);
    // Stop at wraparound. If no identity can be stored, waiting still works.
    while (token && !next.compare_exchange_weak(token, token + 1, std::memory_order_relaxed)) {}
    return token && submitter_token.try_set(token) == 0 ? token : 0;
}

}  // namespace

void SubmitterThread::record() noexcept { token_ = current_submitter_token(); }

bool SubmitterThread::is_current() const noexcept { return token_ && token_ == submitter_token.get(); }

void TaskCompletion::attach(const std::shared_ptr<RunState> &run) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (attached_) throw std::invalid_argument("TaskCompletion is already attached to a submission");
    if (!run->success_fences.empty()) gated_run_ = run;
    submitter_.record();
    attached_ = true;
}

bool TaskCompletion::done() const { return done_.load(std::memory_order_acquire); }

bool TaskCompletion::wait(std::optional<double> timeout) const {
#if SIMPLER_HOST_STRACE
    std::optional<simpler::host_trace::SpanScope> wait_trace;
    if (simpler::host_trace::enabled() && (!timeout || *timeout > 0)) {
        wait_trace.emplace(simpler::host_trace::host_span_name(simpler::host_trace::HostSpan::TaskWait), 0, 0, 1, "");
    }
#endif
    return wait_impl(timeout, [](WaitPath) {});
}

bool TaskCompletion::wait_for_test(std::optional<double> timeout, const std::function<void(WaitPath)> &on_wait) const {
    return wait_impl(timeout, on_wait);
}

template <typename OnWait>
bool TaskCompletion::wait_impl(std::optional<double> timeout, const OnWait &on_wait) const {
    using Clock = std::chrono::steady_clock;
    if (timeout && (!std::isfinite(*timeout) || *timeout < 0)) {
        throw std::invalid_argument("TaskCompletion timeout must be finite and non-negative");
    }
    std::unique_lock<std::mutex> lock(mutex_);
    if (!attached_) throw std::logic_error("TaskCompletion has no submission");
    if (!timeout && !done_.load(std::memory_order_relaxed)) {
        // Success may require the caller to finish submission and resolve a
        // predecessor outside its submit lock. Polling and bounded waits work.
        if (auto run = gated_run_.lock()) {
            const bool building = run->builder.load(std::memory_order_acquire) == std::this_thread::get_id();
            for (const auto &gate : run->success_fences) {
                auto pending = gate.lock();
                if (!pending || !pending->activation_held.load(std::memory_order_acquire)) continue;
                if (pending->predecessor_callback && pending->predecessor_callback->is_current()) {
                    throw std::logic_error(
                        "TaskCompletion.wait() cannot wait for work held by this completion callback"
                    );
                }
                if (building) {
                    throw std::logic_error(
                        "TaskCompletion.wait() cannot block this callback behind a success_predecessor. "
                        "Resolve the predecessor before submitting a feedback loop or wait after submission."
                    );
                }
            }
        }
    }
    const auto ready = [this] {
        return done_.load(std::memory_order_relaxed);
    };
    if (timeout) {
        const auto now = Clock::now();
        const auto duration = std::chrono::duration<double>(*timeout);
        const auto limit = Clock::time_point::max() - now;
        const auto deadline =
            duration >= limit ? Clock::time_point::max() : now + std::chrono::duration_cast<Clock::duration>(duration);
        on_wait(WaitPath::Timed);
        if (!ready_.wait_until(lock, deadline, ready)) return false;
    } else if (submitter_.is_current()) {
        // The submitter needs this result to build the next group. Poll without
        // holding the publisher's lock. The acquire also makes error_ visible.
        on_wait(WaitPath::Poll);
        lock.unlock();
        while (!done()) {}
    } else {
        on_wait(WaitPath::Block);
        ready_.wait(lock, ready);
    }
    if (error_) std::rethrow_exception(error_);
    return true;
}

void TaskCompletion::publish(std::exception_ptr error) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (done_.load(std::memory_order_relaxed)) return;
        error_ = std::move(error);
        done_.store(true, std::memory_order_release);
    }
    ready_.notify_all();
}

void TaskCompletion::succeed() { publish(nullptr); }

void TaskCompletion::fail(std::exception_ptr error) { publish(std::move(error)); }

void TaskCompletion::fail(const std::string &message) {
    try {
        throw std::runtime_error(message);
    } catch (...) {
        publish(std::current_exception());
    }
}

bool try_mark_ready(TaskSlotState &s) {
    if (s.state.load(std::memory_order_acquire) != TaskState::PENDING) return false;
    if (s.fanin_released.load(std::memory_order_acquire) < s.fanin_count.load(std::memory_order_acquire)) return false;
    s.state.store(TaskState::READY, std::memory_order_release);
    return true;
}

std::optional<TaskState> claim_task_failure(TaskSlotState &s, const std::string &message) {
    TaskState current = s.state.load(std::memory_order_acquire);
    while (current == TaskState::PENDING || current == TaskState::READY || current == TaskState::BUILDING) {
        // Copy before the state transition. A failed string allocation must
        // leave the slot claimable rather than publish FAILED without a
        // durable reason or propagation owner.
        std::string durable_message(message.empty() ? "task failed" : message);
        if (s.state.compare_exchange_strong(
                current, TaskState::FAILED, std::memory_order_acq_rel, std::memory_order_acquire
            )) {
            s.failure_message.swap(durable_message);
            if (s.completion) s.completion->fail(s.failure_message);
            // The debt remains set while propagation takes every fallible
            // snapshot for a BUILDING slot. PENDING and READY claims remain
            // exclusively owned by their claimant, so cancellation cannot
            // prepare them concurrently.
            if (current == TaskState::BUILDING) {
                s.failure_propagation_pending.store(true, std::memory_order_release);
            }
            return current;
        }
    }
    return std::nullopt;
}

bool commit_failure_propagation(TaskSlotState &s) noexcept {
    return s.failure_propagation_pending.exchange(false, std::memory_order_acq_rel);
}

void mark_group_members_skipped(TaskSlotState &s, const std::string &message) {
    if (!s.is_group()) return;
    std::lock_guard<std::mutex> lk(s.group_mu);
    const int32_t group_size = s.group_size();
    const size_t size = static_cast<size_t>(group_size);
    const bool repair_bookkeeping = s.group_member_states.size() != size || s.group_member_outcomes.size() != size;

    std::vector<GroupMemberState> member_states;
    std::vector<EndpointOutcome> member_outcomes;
    if (repair_bookkeeping) {
        member_states.assign(size, GroupMemberState::NOT_DISPATCHED);
        member_outcomes.assign(size, EndpointOutcome::SKIPPED);
        std::copy_n(s.group_member_states.begin(), std::min(size, s.group_member_states.size()), member_states.begin());
        std::copy_n(
            s.group_member_outcomes.begin(), std::min(size, s.group_member_outcomes.size()), member_outcomes.begin()
        );
    }

    std::string first_failure_message;
    if (!s.group_failed) {
        first_failure_message = message;
    }

    // Every allocation above completes before either bookkeeping vector is
    // replaced, so an exception cannot expose mismatched sizes to a retry.
    if (repair_bookkeeping) {
        s.group_member_states.swap(member_states);
        s.group_member_outcomes.swap(member_outcomes);
    }
    s.record_group_failure_locked(-1, std::move(first_failure_message));
    for (int32_t i = 0; i < group_size; ++i) {
        GroupMemberState &member_state = s.group_member_states[static_cast<size_t>(i)];
        if (member_state == GroupMemberState::SUCCESS || member_state == GroupMemberState::FAILED ||
            member_state == GroupMemberState::SKIPPED) {
            continue;
        }
        member_state = GroupMemberState::SKIPPED;
        s.group_member_outcomes[static_cast<size_t>(i)] = EndpointOutcome::SKIPPED;
        s.group_terminal_count.fetch_add(1, std::memory_order_acq_rel);
    }
}

// =============================================================================
// ReadyQueue
// =============================================================================

void ReadyQueue::push(TaskSlot slot) { push(INVALID_RUN_ID, slot); }

void ReadyQueue::push(RunId run_id, TaskSlot slot) {
    std::lock_guard<std::mutex> lk(mu_);
    auto [it, inserted] = queues_.try_emplace(run_id);
    if (inserted) run_order_.push_back(run_id);
    it->second.push(slot);
}

bool ReadyQueue::try_pop(TaskSlot &out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (run_order_.empty()) return false;
    auto it = queues_.find(run_order_.front());
    if (it == queues_.end() || it->second.empty()) throw std::logic_error("ReadyQueue: corrupt run order");
    out = it->second.front();
    it->second.pop();
    if (it->second.empty()) {
        queues_.erase(it);
        run_order_.pop_front();
    }
    return true;
}

bool ReadyQueue::try_pop(RunId run_id, TaskSlot &out) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = queues_.find(run_id);
    if (it == queues_.end() || it->second.empty()) return false;
    out = it->second.front();
    it->second.pop();
    if (it->second.empty()) {
        queues_.erase(it);
        auto order_it = std::find(run_order_.begin(), run_order_.end(), run_id);
        if (order_it != run_order_.end()) run_order_.erase(order_it);
    }
    return true;
}

bool ReadyQueue::pop_if_front(std::optional<RunId> run, TaskSlot expected) {
    std::lock_guard<std::mutex> lk(mu_);
    if (run_order_.empty()) return false;
    const auto id = run.value_or(run_order_.front());
    auto it = queues_.find(id);
    if (it == queues_.end() || it->second.empty() || it->second.front() != expected) return false;
    it->second.pop();
    if (it->second.empty()) {
        queues_.erase(it);
        auto order = std::find(run_order_.begin(), run_order_.end(), id);
        if (order != run_order_.end()) run_order_.erase(order);
    }
    return true;
}

bool ReadyQueue::empty() const {
    std::lock_guard<std::mutex> lk(mu_);
    return run_order_.empty();
}

bool ReadyQueue::empty(RunId run_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = queues_.find(run_id);
    return it == queues_.end() || it->second.empty();
}

bool ReadyQueue::try_front(TaskSlot &out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (run_order_.empty()) return false;
    auto it = queues_.find(run_order_.front());
    if (it == queues_.end() || it->second.empty()) throw std::logic_error("ReadyQueue: corrupt run order");
    out = it->second.front();
    return true;
}

bool ReadyQueue::try_front(RunId run_id, TaskSlot &out) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = queues_.find(run_id);
    if (it == queues_.end() || it->second.empty()) return false;
    out = it->second.front();
    return true;
}

void ReadyQueue::erase_run(RunId run_id) {
    std::lock_guard<std::mutex> lk(mu_);
    queues_.erase(run_id);
    auto it = std::find(run_order_.begin(), run_order_.end(), run_id);
    if (it != run_order_.end()) run_order_.erase(it);
}

// =============================================================================
// NextLevelReadyQueues
// =============================================================================

void NextLevelReadyQueues::reset(const std::vector<int32_t> &worker_ids) {
    worker_ids_.clear();
    queues_.clear();
    worker_ids_.reserve(worker_ids.size());
    queues_.reserve(worker_ids.size());
    for (int32_t worker_id : worker_ids) {
        if (worker_id < 0) throw std::invalid_argument("NextLevelReadyQueues::reset: negative worker id");
        for (int32_t existing : worker_ids_) {
            if (existing == worker_id) {
                throw std::invalid_argument("NextLevelReadyQueues::reset: duplicate worker id");
            }
        }
        worker_ids_.push_back(worker_id);
        queues_.push_back(std::make_unique<ReadyQueue>());
    }
}

size_t NextLevelReadyQueues::index_for(int32_t worker_id) const {
    for (size_t i = 0; i < worker_ids_.size(); ++i) {
        if (worker_ids_[i] == worker_id) return i;
    }
    throw std::out_of_range("NextLevelReadyQueues: unknown worker id " + std::to_string(worker_id));
}

void NextLevelReadyQueues::push_single(int32_t worker_id, TaskSlot slot) { queues_[index_for(worker_id)]->push(slot); }

void NextLevelReadyQueues::push_single(int32_t worker_id, RunId run_id, TaskSlot slot) {
    queues_[index_for(worker_id)]->push(run_id, slot);
}

bool NextLevelReadyQueues::try_pop_single(int32_t worker_id, TaskSlot &out) {
    return queues_[index_for(worker_id)]->try_pop(out);
}

bool NextLevelReadyQueues::pop_single_if_front(int32_t worker_id, std::optional<RunId> run, TaskSlot expected) {
    return queues_[index_for(worker_id)]->pop_if_front(run, expected);
}

bool NextLevelReadyQueues::try_front_single(int32_t worker_id, TaskSlot &out) {
    return queues_[index_for(worker_id)]->try_front(out);
}

bool NextLevelReadyQueues::try_front_single(int32_t worker_id, RunId run_id, TaskSlot &out) {
    return queues_[index_for(worker_id)]->try_front(run_id, out);
}

bool NextLevelReadyQueues::try_pop_single(int32_t worker_id, RunId run_id, TaskSlot &out) {
    return queues_[index_for(worker_id)]->try_pop(run_id, out);
}

void NextLevelReadyQueues::push_group(TaskSlot slot) { group_queue_.push(slot); }
void NextLevelReadyQueues::push_group(RunId run_id, TaskSlot slot) { group_queue_.push(run_id, slot); }

bool NextLevelReadyQueues::try_front_group(TaskSlot &out) { return group_queue_.try_front(out); }
bool NextLevelReadyQueues::try_front_group(RunId run_id, TaskSlot &out) { return group_queue_.try_front(run_id, out); }

bool NextLevelReadyQueues::try_pop_group(TaskSlot &out) { return group_queue_.try_pop(out); }
bool NextLevelReadyQueues::try_pop_group(RunId run_id, TaskSlot &out) { return group_queue_.try_pop(run_id, out); }

bool NextLevelReadyQueues::groups_empty() const { return group_queue_.empty(); }
bool NextLevelReadyQueues::groups_empty(RunId run_id) const { return group_queue_.empty(run_id); }

bool NextLevelReadyQueues::single_empty(int32_t worker_id, RunId run_id) const {
    return queues_[index_for(worker_id)]->empty(run_id);
}

bool NextLevelReadyQueues::singles_empty(RunId run_id) const {
    for (const auto &queue : queues_) {
        if (!queue->empty(run_id)) return false;
    }
    return true;
}

void NextLevelReadyQueues::erase_run(RunId run_id) {
    group_queue_.erase_run(run_id);
    for (const auto &queue : queues_)
        queue->erase_run(run_id);
}

void DirectedSubReadyQueues::push_single(int32_t worker_id, RunId run_id, TaskSlot slot) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto [it, inserted] = pending_.try_emplace(worker_id);
    try {
        it->second.push(run_id, slot);
    } catch (...) {
        if (inserted) pending_.erase(it);
        throw;
    }
}

bool DirectedSubReadyQueues::try_front_single(int32_t worker_id, std::optional<RunId> run_id, TaskSlot &out) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = pending_.find(worker_id);
    if (it == pending_.end()) return false;
    return run_id ? it->second.try_front(*run_id, out) : it->second.try_front(out);
}

bool DirectedSubReadyQueues::pop_single_if_front(int32_t worker_id, std::optional<RunId> run_id, TaskSlot expected) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = pending_.find(worker_id);
    if (it == pending_.end() || !it->second.pop_if_front(run_id, expected)) return false;
    if (it->second.empty()) pending_.erase(it);
    return true;
}

std::vector<int32_t> DirectedSubReadyQueues::pending_worker_ids() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<int32_t> result;
    result.reserve(pending_.size());
    for (const auto &entry : pending_)
        result.push_back(entry.first);
    return result;
}

void DirectedSubReadyQueues::erase_run(RunId run_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = pending_.begin(); it != pending_.end();) {
        it->second.erase_run(run_id);
        if (it->second.empty()) it = pending_.erase(it);
        else ++it;
    }
}
