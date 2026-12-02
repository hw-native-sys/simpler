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

#include <gtest/gtest.h>
#include <poll.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <future>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "call_config.h"
#include "common/host_span.h"
#include "common/host_span_names.h"
#include "common/host_span_scope.h"
#include "orchestrator.h"
#include "ring.h"
#include "scheduler.h"
#include "scope.h"
#include "tensormap.h"
#include "types.h"
#include "worker_manager.h"
#include "task_args.h"

namespace {

std::mutex captured_host_spans_mu;
std::vector<std::string> captured_host_span_names;
std::vector<std::string> captured_host_span_attributes;
std::atomic<bool> captured_host_spans_enabled{true};

class ScopedHostSpanCapture {
public:
    explicit ScopedHostSpanCapture(bool enabled = true) {
        captured_host_spans_enabled.store(enabled, std::memory_order_release);
        std::lock_guard<std::mutex> lk(captured_host_spans_mu);
        captured_host_span_names.clear();
        captured_host_span_attributes.clear();
    }

    ~ScopedHostSpanCapture() { captured_host_spans_enabled.store(true, std::memory_order_release); }

    ScopedHostSpanCapture(const ScopedHostSpanCapture &) = delete;
    ScopedHostSpanCapture &operator=(const ScopedHostSpanCapture &) = delete;
};

bool captured_host_span(const std::string &name) {
    std::lock_guard<std::mutex> lk(captured_host_spans_mu);
    return std::find(captured_host_span_names.begin(), captured_host_span_names.end(), name) !=
           captured_host_span_names.end();
}

bool captured_host_spans_empty() {
    std::lock_guard<std::mutex> lk(captured_host_spans_mu);
    return captured_host_span_names.empty();
}

// The attributes of the first span emitted under `name`, or "" if none was.
std::string captured_host_span_attrs(const std::string &name) {
    std::lock_guard<std::mutex> lk(captured_host_spans_mu);
    for (size_t i = 0; i < captured_host_span_names.size(); ++i) {
        if (captured_host_span_names[i] == name) return captured_host_span_attributes[i];
    }
    return "";
}

}  // namespace

extern "C" int unified_log_host_span_enabled() {
    return captured_host_spans_enabled.load(std::memory_order_acquire) ? 1 : 0;
}

extern "C" SimplerHostTraceState *unified_log_host_trace_state() {
    static thread_local SimplerHostTraceState state{};
    return &state;
}

extern "C" void unified_log_host_span(const SimplerHostSpan *span) {
    if (span == nullptr || span->name == nullptr) return;
    std::lock_guard<std::mutex> lk(captured_host_spans_mu);
    captured_host_span_names.emplace_back(span->name);
    captured_host_span_attributes.emplace_back(span->attributes == nullptr ? "" : span->attributes);
}

// ---------------------------------------------------------------------------
// Scheduler fixture. The test decides when the endpoint reports terminal delivery.
// Endpoint wire encoding and route identity have their own MPI transport tests.
struct ControlledWorker {
    struct Record {
        uint8_t callable_hash0;
        uint64_t tensor_key;
    };
    std::mutex dispatched_mu;
    std::vector<Record> dispatched;
    std::atomic<bool> is_running{false};
    std::condition_variable changed;
    bool draining{false};
    std::optional<WorkerEndpointProgress> current;
    std::deque<WorkerEndpointProgress> ready;
    RunId active_run{INVALID_RUN_ID};
    RunId cancelled_run{INVALID_RUN_ID};

    class Endpoint final : public WorkerEndpoint {
    public:
        Endpoint(ControlledWorker &owner, int id, bool sub) :
            owner_(owner) {
            caps_.worker_id = id;
            caps_.kind = sub ? WorkerEndpointKind::REMOTE_SUB : WorkerEndpointKind::REMOTE_L2;
            caps_.supports_task_dispatch = true;
        }
        const WorkerEndpointCaps &caps() const override { return caps_; }
        void submit_progress(Ring *ring, const WorkerDispatch &dispatch) override {
            auto *slot = ring->slot_state(dispatch.task_slot);
            const auto &args = slot->args(dispatch.group_index);
            std::lock_guard<std::mutex> lk(owner_.dispatched_mu);
            owner_.dispatched.push_back(
                {slot->callable.digest[0], args.tensor_count() ? args.tensor(0).buffer.identity.buffer_id : 0}
            );
            WorkerEndpointProgress event{};
            event.kind = WorkerProgressKind::COMPLETED;
            event.dispatch = dispatch;
            event.completion.task_slot = dispatch.task_slot;
            event.completion.group_index = dispatch.group_index;
            event.completion.worker_id = caps_.worker_id;
            event.completion.outcome = EndpointOutcome::SUCCESS;
            owner_.current = event;
            owner_.active_run = slot->run_id;
            owner_.is_running.store(true);
            if (owner_.draining) owner_.finish_locked({});
            owner_.changed.notify_all();
        }
        bool poll_progress(WorkerEndpointProgress &event) override {
            std::lock_guard<std::mutex> lk(owner_.dispatched_mu);
            if (owner_.ready.empty()) return false;
            event = std::move(owner_.ready.front());
            owner_.ready.pop_front();
            return true;
        }
        void request_peer_cancel(RunId run) override {
            std::lock_guard<std::mutex> lk(owner_.dispatched_mu);
            if (owner_.active_run == run) {
                owner_.cancelled_run = run;
                owner_.changed.notify_all();
            }
        }
        void request_progress_stop() noexcept override { owner_.drain(); }

    private:
        ControlledWorker &owner_;
        WorkerEndpointCaps caps_;
    };

    std::unique_ptr<WorkerEndpoint> endpoint(int id, bool sub = false) {
        return std::make_unique<Endpoint>(*this, id, sub);
    }
    void wait_running() {
        std::unique_lock<std::mutex> lk(dispatched_mu);
        ASSERT_TRUE(changed.wait_for(lk, std::chrono::seconds(5), [this] {
            return is_running.load();
        }));
    }
    void wait_cancelled(RunId run) {
        std::unique_lock<std::mutex> lk(dispatched_mu);
        ASSERT_TRUE(changed.wait_for(lk, std::chrono::seconds(5), [this, run] {
            return cancelled_run == run;
        }));
    }
    int dispatched_count() {
        std::lock_guard<std::mutex> lk(dispatched_mu);
        return static_cast<int>(dispatched.size());
    }
    void finish_locked(const std::string &message) {
        if (!current) return;
        if (!message.empty()) {
            current->completion.error_message = message;
            current->completion.outcome = EndpointOutcome::TASK_FAILURE;
        }
        ready.push_back(std::move(*current));
        current.reset();
        active_run = INVALID_RUN_ID;
        is_running.store(false);
        changed.notify_all();
    }
    void complete_with_error(const std::string &message) {
        std::lock_guard<std::mutex> lk(dispatched_mu);
        finish_locked(message);
    }
    void complete() { complete_with_error({}); }
    void drain() {
        std::lock_guard<std::mutex> lk(dispatched_mu);
        draining = true;
        finish_locked({});
    }
};

class FakeEndpoint final : public WorkerEndpoint {
public:
    explicit FakeEndpoint(int32_t worker_id, std::atomic<int> *prepare_count = nullptr) :
        prepare_count_(prepare_count) {
        caps_.kind = WorkerEndpointKind::REMOTE_L3;
        caps_.worker_id = worker_id;
        caps_.remote = true;
        caps_.transport = "test-remote";
    }

    const WorkerEndpointCaps &caps() const override { return caps_; }

    // Immediate success: submit_progress queues the completion the very next
    // poll_progress reports, so a dispatch through this endpoint finishes
    // without any test-side stepping.
    void submit_progress(Ring *, const WorkerDispatch &dispatch) override {
        std::lock_guard<std::mutex> lk(mu_);
        WorkerEndpointProgress progress;
        progress.kind = WorkerProgressKind::COMPLETED;
        progress.dispatch = dispatch;
        progress.completion.task_slot = dispatch.task_slot;
        progress.completion.group_index = dispatch.group_index;
        progress.completion.outcome = EndpointOutcome::SUCCESS;
        events_.push_back(progress);
    }

    bool poll_progress(WorkerEndpointProgress &progress) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (events_.empty()) return false;
        progress = events_.front();
        events_.pop_front();
        return true;
    }

    bool activate_progress(RunId) override { return true; }

    void control_prepare(const uint8_t *) override {
        if (prepare_count_ != nullptr) prepare_count_->fetch_add(1, std::memory_order_relaxed);
    }

private:
    WorkerEndpointCaps caps_;
    std::atomic<int> *prepare_count_{nullptr};
    std::mutex mu_;
    std::deque<WorkerEndpointProgress> events_;
};

class DeterministicProgressEndpoint final : public WorkerEndpoint {
public:
    explicit DeterministicProgressEndpoint(int32_t worker_id = 0, uint32_t max_inflight_tasks = 2) {
        caps_.worker_id = worker_id;
        caps_.max_inflight_tasks = max_inflight_tasks;
        caps_.supports_frame_staging = true;
    }

    const WorkerEndpointCaps &caps() const override {
        caps_call_count_.fetch_add(1, std::memory_order_relaxed);
        return caps_;
    }

    size_t caps_call_count() const { return caps_call_count_.load(std::memory_order_relaxed); }

    void submit_progress(Ring *ring, const WorkerDispatch &dispatch) override {
        ProgressCall call(*this);
        {
            std::unique_lock<std::mutex> gate_lk(submit_gate_mu_);
            if (block_submit_) {
                submit_entered_ = true;
                submit_gate_cv_.notify_all();
                submit_gate_cv_.wait(gate_lk, [this] {
                    return release_submit_;
                });
                block_submit_ = false;
            }
        }
        RunId run_id = INVALID_RUN_ID;
        if (ring != nullptr) {
            TaskSlotState *slot = ring->slot_state(dispatch.task_slot);
            if (slot != nullptr) run_id = slot->run_id;
        }
        std::lock_guard<std::mutex> lk(mu_);
        submitted_.push_back(dispatch);
        outstanding_.emplace(dispatch.dispatch_id, Outstanding{dispatch, run_id});
        cv_.notify_all();
        if (throw_submit_after_publication_) {
            throw_submit_after_publication_ = false;
            throw std::runtime_error("injected submit failure after publication");
        }
    }

    bool poll_progress(WorkerEndpointProgress &progress) override {
        ProgressCall call(*this);
        std::lock_guard<std::mutex> lk(mu_);
        if (throw_poll_once_) {
            throw_poll_once_ = false;
            throw std::runtime_error("injected poll failure");
        }
        if (events_.empty()) return false;
        progress = std::move(events_.front());
        events_.pop_front();
        if (progress.kind == WorkerProgressKind::COMPLETED) {
            outstanding_.erase(progress.dispatch.dispatch_id);
        }
        return true;
    }

    bool activate_progress(RunId run_id) override {
        ProgressCall call(*this);
        std::lock_guard<std::mutex> lk(mu_);
        ++activation_attempts_[run_id];
        if (std::any_of(outstanding_.begin(), outstanding_.end(), [run_id](const auto &entry) {
                return entry.second.run_id != INVALID_RUN_ID && entry.second.run_id < run_id;
            })) {
            activation_while_older_run_outstanding_.insert(run_id);
        }
        for (const auto &[dispatch_id, outstanding] : outstanding_) {
            (void)dispatch_id;
            if (outstanding.dispatch.prepare_only && outstanding.run_id == run_id) {
                if (declined_activation_attempts_ != 0) {
                    --declined_activation_attempts_;
                    return false;
                }
                activated_runs_.insert(run_id);
                cv_.notify_all();
                return true;
            }
        }
        return false;
    }

    void request_progress_stop() noexcept override {
        ProgressCall call(*this);
        std::lock_guard<std::mutex> lk(mu_);
        stop_requested_ = true;
        ++stop_request_count_;
        if (stop_request_count_ >= stop_terminalization_request_) terminalize_outstanding_locked();
        cv_.notify_all();
    }

    void report_progress_error(const std::string &reason) override {
        ProgressCall call(*this);
        std::lock_guard<std::mutex> lk(mu_);
        progress_error_ = reason;
        terminalize_outstanding_locked();
        cv_.notify_all();
    }

    bool report_submission_error(const WorkerDispatch &dispatch, const std::string &reason) override {
        ProgressCall call(*this);
        std::lock_guard<std::mutex> lk(mu_);
        const bool endpoint_owned = outstanding_.count(dispatch.dispatch_id) != 0;
        progress_error_ = reason;
        terminalize_outstanding_locked();
        cv_.notify_all();
        return endpoint_owned;
    }

    bool wait_submitted(size_t count, std::chrono::milliseconds timeout = std::chrono::seconds(3)) {
        std::unique_lock<std::mutex> lk(mu_);
        return cv_.wait_for(lk, timeout, [this, count] {
            return submitted_.size() >= count;
        });
    }

    size_t activation_attempts(RunId run_id) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto found = activation_attempts_.find(run_id);
        return found == activation_attempts_.end() ? 0 : found->second;
    }

    bool activation_while_older_run_outstanding(RunId run_id) const {
        std::lock_guard<std::mutex> lk(mu_);
        return activation_while_older_run_outstanding_.count(run_id) != 0;
    }

    void decline_next_activation_attempts(size_t attempts) {
        std::lock_guard<std::mutex> lk(mu_);
        declined_activation_attempts_ = attempts;
    }

    void emit_staged(const WorkerDispatch &dispatch, WorkerPreparationDisposition disposition) {
        std::lock_guard<std::mutex> lk(mu_);
        WorkerEndpointProgress progress;
        progress.kind = WorkerProgressKind::FRAME_STAGED;
        progress.dispatch = dispatch;
        progress.preparation_disposition = disposition;
        events_.push_back(std::move(progress));
    }

    bool wait_activated(RunId run_id, std::chrono::milliseconds timeout = std::chrono::seconds(3)) {
        std::unique_lock<std::mutex> lk(mu_);
        return cv_.wait_for(lk, timeout, [this, run_id] {
            return activated_runs_.count(run_id) != 0;
        });
    }

    bool wait_stop_requested(std::chrono::milliseconds timeout = std::chrono::seconds(3)) {
        std::unique_lock<std::mutex> lk(mu_);
        return cv_.wait_for(lk, timeout, [this] {
            return stop_requested_;
        });
    }

    void terminalize_after_stop_request(size_t request_count) {
        std::lock_guard<std::mutex> lk(mu_);
        stop_terminalization_request_ = request_count;
    }

    void throw_on_next_poll() {
        std::lock_guard<std::mutex> lk(mu_);
        throw_poll_once_ = true;
    }

    void block_next_submit() {
        std::lock_guard<std::mutex> lk(submit_gate_mu_);
        block_submit_ = true;
        submit_entered_ = false;
        release_submit_ = false;
    }

    bool wait_submit_entered(std::chrono::milliseconds timeout = std::chrono::seconds(3)) {
        std::unique_lock<std::mutex> lk(submit_gate_mu_);
        return submit_gate_cv_.wait_for(lk, timeout, [this] {
            return submit_entered_;
        });
    }

    void release_blocked_submit() {
        std::lock_guard<std::mutex> lk(submit_gate_mu_);
        release_submit_ = true;
        submit_gate_cv_.notify_all();
    }

    void throw_after_next_submit_publication() {
        std::lock_guard<std::mutex> lk(mu_);
        throw_submit_after_publication_ = true;
    }

    bool wait_progress_error(std::chrono::milliseconds timeout = std::chrono::seconds(3)) {
        std::unique_lock<std::mutex> lk(mu_);
        return cv_.wait_for(lk, timeout, [this] {
            return !progress_error_.empty();
        });
    }

    std::string progress_error() const {
        std::lock_guard<std::mutex> lk(mu_);
        return progress_error_;
    }

    size_t stop_request_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return stop_request_count_;
    }

    void force_stop_terminalization() {
        std::lock_guard<std::mutex> lk(mu_);
        terminalize_outstanding_locked();
        cv_.notify_all();
    }

    std::vector<WorkerDispatch> submitted() const {
        std::lock_guard<std::mutex> lk(mu_);
        return submitted_;
    }

    void emit(WorkerProgressKind kind, const WorkerDispatch &dispatch) {
        std::lock_guard<std::mutex> lk(mu_);
        WorkerEndpointProgress progress;
        progress.kind = kind;
        progress.dispatch = dispatch;
        if (kind == WorkerProgressKind::COMPLETED) {
            progress.completion =
                WorkerCompletion{dispatch.task_slot, dispatch.group_index, EndpointOutcome::SUCCESS, {}};
        }
        events_.push_back(std::move(progress));
        cv_.notify_all();
    }

    int max_concurrent_progress_calls() const { return max_concurrent_calls_.load(std::memory_order_acquire); }
    bool progress_owner_changed() const {
        std::lock_guard<std::mutex> lk(owner_mu_);
        return progress_owner_changed_;
    }
    std::thread::id progress_owner() const {
        std::lock_guard<std::mutex> lk(owner_mu_);
        return progress_owner_;
    }

private:
    struct Outstanding {
        WorkerDispatch dispatch;
        RunId run_id{INVALID_RUN_ID};
    };

    class ProgressCall {
    public:
        explicit ProgressCall(DeterministicProgressEndpoint &endpoint) :
            endpoint_(endpoint) {
            endpoint_.enter_progress_call();
        }
        ~ProgressCall() { endpoint_.leave_progress_call(); }

    private:
        DeterministicProgressEndpoint &endpoint_;
    };

    void enter_progress_call() {
        int current = concurrent_calls_.fetch_add(1, std::memory_order_acq_rel) + 1;
        int observed = max_concurrent_calls_.load(std::memory_order_acquire);
        while (current > observed &&
               !max_concurrent_calls_.compare_exchange_weak(observed, current, std::memory_order_acq_rel)) {}
        std::lock_guard<std::mutex> lk(owner_mu_);
        if (progress_owner_ == std::thread::id{}) {
            progress_owner_ = std::this_thread::get_id();
        } else if (progress_owner_ != std::this_thread::get_id()) {
            progress_owner_changed_ = true;
        }
    }

    void leave_progress_call() { concurrent_calls_.fetch_sub(1, std::memory_order_acq_rel); }

    void terminalize_outstanding_locked() {
        if (stop_terminalized_) return;
        stop_terminalized_ = true;
        for (const auto &[dispatch_id, outstanding] : outstanding_) {
            (void)dispatch_id;
            WorkerEndpointProgress progress;
            progress.kind = WorkerProgressKind::COMPLETED;
            progress.dispatch = outstanding.dispatch;
            progress.completion = WorkerCompletion{
                outstanding.dispatch.task_slot, outstanding.dispatch.group_index, EndpointOutcome::ENDPOINT_FAILURE,
                "test endpoint stopped"
            };
            events_.push_back(std::move(progress));
        }
    }

    WorkerEndpointCaps caps_;
    mutable std::atomic<size_t> caps_call_count_{0};
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::vector<WorkerDispatch> submitted_;
    std::unordered_map<uint64_t, Outstanding> outstanding_;
    std::deque<WorkerEndpointProgress> events_;
    std::set<RunId> activated_runs_;
    std::map<RunId, size_t> activation_attempts_;
    std::set<RunId> activation_while_older_run_outstanding_;
    size_t declined_activation_attempts_{0};
    bool stop_requested_{false};
    bool stop_terminalized_{false};
    size_t stop_request_count_{0};
    size_t stop_terminalization_request_{1};
    bool throw_poll_once_{false};
    bool throw_submit_after_publication_{false};
    std::string progress_error_;
    std::mutex submit_gate_mu_;
    std::condition_variable submit_gate_cv_;
    bool block_submit_{false};
    bool submit_entered_{false};
    bool release_submit_{false};
    std::atomic<int> concurrent_calls_{0};
    std::atomic<int> max_concurrent_calls_{0};
    mutable std::mutex owner_mu_;
    std::thread::id progress_owner_{};
    bool progress_owner_changed_{false};
};

static TaskSlot make_progress_slot(Ring &ring, RunId run_id, uint32_t pipeline_slot, uint64_t generation) {
    AllocResult allocation = ring.alloc(/*heap_bytes=*/0, /*depth=*/0);
    if (allocation.slot == INVALID_SLOT) return INVALID_SLOT;
    TaskSlotState *slot = ring.slot_state(allocation.slot);
    if (slot == nullptr) return INVALID_SLOT;
    slot->reset();
    slot->run_id = run_id;
    slot->pipeline_lease = PipelineSlotLease{pipeline_slot, 0, generation};
    return allocation.slot;
}

// Poll an endpoint until it reports one progress event, or the budget expires.
static bool poll_until(WorkerEndpoint &endpoint, WorkerEndpointProgress &progress) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (std::chrono::steady_clock::now() < deadline) {
        if (endpoint.poll_progress(progress)) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return false;
}

// ---------------------------------------------------------------------------
// Helper: build a TaskArgs whose only tensor has the given (data, tag).
// ---------------------------------------------------------------------------

// A valid wire Tensor over a 1-byte POSIX_SHM backing, keyed by `buffer_id`. The dispatch path
// decodes it with TaskArgsView::tensors, which validates every element, so the descriptor must be
// well-formed (magic, non-zero generation, strides, an extent that fits the backing).
static Tensor wire_tensor(uint64_t buffer_id) {
    Tensor t{};
    t.buffer.magic = BUFFER_DESCRIPTOR_MAGIC;
    t.buffer.address_space = static_cast<uint8_t>(AddressSpace::HOST);
    t.buffer.access = static_cast<uint8_t>(AccessMode::READWRITE);
    t.buffer.backend_kind = static_cast<uint8_t>(BackendKind::POSIX_SHM);
    t.buffer.nbytes = 1;
    t.buffer.identity.buffer_id = buffer_id;
    t.buffer.identity.generation = 1;
    // A POSIX_SHM descriptor names its backing; nothing here opens it, but the wire schema requires
    // the name to be present and printable, and every element a TaskArgsView hands out is validated.
    const std::string shm_name = "psm_sched_" + std::to_string(buffer_id);
    t.buffer.body_len = static_cast<uint16_t>(shm_name.size());
    std::memcpy(t.buffer.body, shm_name.data(), shm_name.size());
    t.ndims = 1;
    t.shapes[0] = 1;
    t.strides[0] = 1;
    t.dtype = DataType::UINT8;
    return t;
}

static TaskArgs single_tensor_args(uint64_t data_ptr, TensorArgType tag) {
    TaskArgs a;
    Tensor t = wire_tensor(data_ptr);
    a.add_tensor(t, tag);
    return a;
}

static CallableIdentity C(uint8_t seed) {
    CallableIdentity c;
    c.digest.fill(seed);
    return c;
}

// ---------------------------------------------------------------------------
// Fixture
// ---------------------------------------------------------------------------

// The claim is what makes "pop a READY slot" and "dispatch it" one decision.
// A cancelling run moves its unstarted slots out of READY and consumes them;
// anything the scheduler had already popped must lose the race rather than
// overwrite that state with RUNNING.
TEST(ClaimForDispatch, OnlyAReadySlotCanBeClaimed) {
    TaskSlotState s;

    s.state.store(TaskState::READY, std::memory_order_release);
    EXPECT_TRUE(claim_for_dispatch(s));
    EXPECT_EQ(s.state.load(std::memory_order_acquire), TaskState::RUNNING);

    // Already claimed by this scheduler: a second claim must not re-dispatch.
    EXPECT_FALSE(claim_for_dispatch(s));
    EXPECT_EQ(s.state.load(std::memory_order_acquire), TaskState::RUNNING);

    // Cancelled between the pop and here — the cancelling path owns it now.
    // BUILDING is in the list for a different reason: a slot whose submit has
    // not published it has no final args or fanin count to dispatch on.
    for (TaskState taken :
         {TaskState::FAILED, TaskState::COMPLETED, TaskState::CONSUMED, TaskState::PENDING, TaskState::BUILDING}) {
        s.state.store(taken, std::memory_order_release);
        EXPECT_FALSE(claim_for_dispatch(s)) << "claimed a slot in state " << static_cast<int>(taken);
        EXPECT_EQ(s.state.load(std::memory_order_acquire), taken) << "claim overwrote a state it did not own";
    }
}

// Every failing path — a device completion poisoning its consumers, a run
// cancellation, and a submit that wired onto a producer that had already
// failed — moves a task to FAILED through this one exchange, so exactly one of
// them writes the message and runs the propagation.
TEST(ClaimTaskFailure, ReportsThePriorStateAndIsWonOnce) {
    TaskSlotState s;

    for (TaskState claimable : {TaskState::PENDING, TaskState::READY, TaskState::BUILDING}) {
        s.state.store(claimable, std::memory_order_release);
        s.failure_message.clear();

        std::optional<TaskState> won = claim_task_failure(s, "first");
        ASSERT_TRUE(won.has_value()) << "refused a claimable slot in state " << static_cast<int>(claimable);
        EXPECT_EQ(*won, claimable) << "claim did not report the state it took the slot from";
        EXPECT_EQ(s.state.load(std::memory_order_acquire), TaskState::FAILED);
        EXPECT_EQ(s.failure_message, "first");
        EXPECT_EQ(s.failure_propagation_pending.load(std::memory_order_acquire), claimable == TaskState::BUILDING)
            << "only a mid-wiring claim may advertise propagation takeover debt";

        // A second path reaching the same slot must not overwrite the reason
        // the first one recorded.
        EXPECT_FALSE(claim_task_failure(s, "second").has_value());
        EXPECT_EQ(s.failure_message, "first");

        s.failure_propagation_pending.store(false, std::memory_order_release);
    }
}

TEST(MarkGroupMembersSkipped, RepairsBothBookkeepingVectorsAsOneTransaction) {
    TaskSlotState s;
    s.is_group_ = true;
    s.task_args_list.resize(2);
    s.group_member_states.assign(2, GroupMemberState::NOT_DISPATCHED);
    s.group_member_outcomes.clear();

    mark_group_members_skipped(s, "cancelled");

    ASSERT_EQ(s.group_member_states.size(), 2u);
    ASSERT_EQ(s.group_member_outcomes.size(), 2u);
    EXPECT_EQ(s.group_member_states[0], GroupMemberState::SKIPPED);
    EXPECT_EQ(s.group_member_states[1], GroupMemberState::SKIPPED);
    EXPECT_EQ(s.group_member_outcomes[0], EndpointOutcome::SKIPPED);
    EXPECT_EQ(s.group_member_outcomes[1], EndpointOutcome::SKIPPED);
    EXPECT_EQ(s.group_terminal_count.load(std::memory_order_acquire), 2);
}

// Readiness is one decision over two fields that different threads own.
// Judging the count outside the transition lets a producer pass a comparison
// against a count submit has not published, then act on it after submit has —
// dispatching a task whose remaining producers are still running.
TEST(TryMarkReady, JudgesThePublishedCountNotTheOneItArrivedWith) {
    TaskSlotState s;
    s.state.store(TaskState::BUILDING, std::memory_order_release);

    // A producer completes while the slot is still building. The count it can
    // see is zero, which any release count passes — but nothing is readiable
    // yet, and the release is not lost either.
    s.fanin_released.store(1, std::memory_order_release);
    EXPECT_FALSE(try_mark_ready(s));

    // Submit publishes two live producers alongside the transition.
    {
        std::lock_guard<std::mutex> lk(s.fanout_mu);
        s.fanin_count.store(2, std::memory_order_release);
        s.state.store(TaskState::PENDING, std::memory_order_release);
    }
    EXPECT_FALSE(try_mark_ready(s)) << "one of two producers released and the task was marked ready";

    s.fanin_released.store(2, std::memory_order_release);
    EXPECT_TRUE(try_mark_ready(s));
    EXPECT_EQ(s.state.load(std::memory_order_acquire), TaskState::READY);

    // Exactly one caller owns the enqueue.
    EXPECT_FALSE(try_mark_ready(s));
}

// The publication is not a moment another thread can slip through. A producer
// that has already completed is held outside it for its whole duration, so
// there is no instant at which the slot is PENDING with a count only half the
// deciders have seen — which is the state that dispatches a task whose
// remaining producers are still running.
TEST(TryMarkReady, NoProducerTransitionsTheSlotWhileThePublicationHoldsIt) {
    TaskSlotState s;
    s.state.store(TaskState::BUILDING, std::memory_order_release);
    s.fanin_count.store(0, std::memory_order_release);

    std::atomic<bool> producer_marked_ready{false};
    std::unique_lock<std::mutex> publishing(s.fanout_mu);

    std::thread producer([&] {
        s.fanin_released.fetch_add(1, std::memory_order_acq_rel);
        producer_marked_ready.store(try_mark_ready(s), std::memory_order_release);
    });

    // The producer's release has landed and its decision is now in flight.
    while (s.fanin_released.load(std::memory_order_acquire) == 0)
        std::this_thread::yield();

    // Publish two live producers alongside the transition, then stay in the
    // critical section: a decider that judged the count before entering it
    // would take PENDING to READY right here.
    s.fanin_count.store(2, std::memory_order_release);
    s.state.store(TaskState::PENDING, std::memory_order_release);
    for (int i = 0; i < 1000; ++i)
        std::this_thread::yield();
    EXPECT_EQ(s.state.load(std::memory_order_acquire), TaskState::PENDING)
        << "a producer transitioned the slot from inside the publication";

    publishing.unlock();
    producer.join();
    EXPECT_FALSE(producer_marked_ready.load(std::memory_order_acquire));
    EXPECT_EQ(s.state.load(std::memory_order_acquire), TaskState::PENDING)
        << "a task was made ready with a live producer still running";
}

TEST(ClaimTaskFailure, RefusesASlotItDoesNotOwn) {
    TaskSlotState s;

    // RUNNING is the device's until its completion arrives; the rest are
    // already terminal, and resurrecting one would release its dependency
    // references a second time.
    for (TaskState owned :
         {TaskState::RUNNING, TaskState::COMPLETED, TaskState::FAILED, TaskState::CONSUMED, TaskState::FREE}) {
        s.state.store(owned, std::memory_order_release);
        s.failure_message.clear();
        EXPECT_FALSE(claim_task_failure(s, "cancelled").has_value())
            << "claimed a slot in state " << static_cast<int>(owned);
        EXPECT_EQ(s.state.load(std::memory_order_acquire), owned);
        EXPECT_TRUE(s.failure_message.empty());
    }
}

struct SchedulerFixture : public ::testing::Test {
    TensorMap tm;
    Ring allocator;
    Scope scope;
    ReadyQueue rq_sub;
    NextLevelReadyQueues rq_next_level;
    Orchestrator orch;
    ControlledWorker mock_worker;
    WorkerManager manager;
    Scheduler sched;
    CallConfig cfg;
    RunId run_id{INVALID_RUN_ID};

    std::vector<TaskSlot> consumed_slots;
    std::mutex consumed_mu;

    // Set by a test before the Scheduler reaches a claim; see
    // Scheduler::Config::before_claim_cb.
    std::function<void(TaskSlot)> before_claim_hook;

    TaskSlotState &S(TaskSlot id) { return *allocator.slot_state(id); }

    void SetUp() override {
        allocator.init(/*heap_bytes=*/1ULL << 20);

        manager.add_next_level_endpoint(mock_worker.endpoint(0));
        manager.start(
            &allocator,
            [this](WorkerCompletion completion) {
                sched.worker_done(std::move(completion));
            },
            [this](WorkerDispatch dispatch) {
                orch.mark_task_accepted(dispatch.task_slot);
            }
        );
        rq_next_level.reset(manager.next_level_worker_ids());
        orch.init(&tm, &allocator, &scope, &rq_sub, &rq_next_level, &manager, [this] {
            sched.notify_ready();
        });
        run_id = orch.begin_run();

        Scheduler::Config c;
        c.ring = &allocator;
        c.ready_sub_queue = &rq_sub;
        c.ready_next_level_queues = &rq_next_level;
        c.manager = &manager;
        c.enqueue_ready_cb = [this](TaskSlot slot) {
            orch.enqueue_ready(slot);
        };
        // Same gate Worker::start installs: an active run that is also the
        // EXECUTING FIFO head and still owns its pipeline lease. Testing
        // against the weaker active_run_id() would let a slot dispatch here
        // that production refuses.
        c.active_run_cb = [this] {
            return orch.dispatchable_run_id();
        };
        c.on_consumed_cb = [this](TaskSlot s) {
            orch.on_consumed(s);
            std::lock_guard<std::mutex> lk(consumed_mu);
            consumed_slots.push_back(s);
        };
        c.on_task_failed_cb = [this](TaskSlot s, const std::string &message) {
            orch.report_task_error(s, message);
        };
        c.before_claim_cb = [this](TaskSlot slot) {
            if (before_claim_hook) before_claim_hook(slot);
        };
        sched.start(c);
    }

    void TearDown() override {
        mock_worker.drain();
        sched.stop();
        manager.stop();
        allocator.shutdown();
    }

    void wait_consumed(TaskSlot slot, int timeout_ms = 500) {
        auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (std::chrono::steady_clock::now() < deadline) {
            {
                std::lock_guard<std::mutex> lk(consumed_mu);
                for (TaskSlot s : consumed_slots)
                    if (s == slot) return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        FAIL() << "Timed out waiting for slot " << slot << " to be consumed";
    }
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

TEST(WorkerManagerTest, StartRejectsDuplicateNextLevelWorkerId) {
    Ring allocator;
    allocator.init(/*heap_bytes=*/0);
    WorkerManager manager;

    manager.add_next_level_endpoint(std::make_unique<FakeEndpoint>(0));
    manager.add_next_level_endpoint(std::make_unique<FakeEndpoint>(0));

    bool threw = false;
    try {
        manager.start(&allocator, [](WorkerCompletion) {}, {});
    } catch (const std::runtime_error &e) {
        threw = true;
        EXPECT_NE(std::string(e.what()).find("duplicate NEXT_LEVEL worker_id 0"), std::string::npos);
    }

    manager.stop();
    allocator.shutdown();
    EXPECT_TRUE(threw);
}

TEST(WorkerManagerTest, SchedulerOwnsProgressAcrossWorkerEndpoints) {
    Ring allocator;
    ReadyQueue ready_sub;
    NextLevelReadyQueues ready_next;
    WorkerManager manager;
    Scheduler scheduler;
    allocator.init(/*heap_bytes=*/0);

    auto endpoint0 = std::make_unique<DeterministicProgressEndpoint>(0, 1);
    auto endpoint1 = std::make_unique<DeterministicProgressEndpoint>(1, 1);
    DeterministicProgressEndpoint *endpoint0_ptr = endpoint0.get();
    DeterministicProgressEndpoint *endpoint1_ptr = endpoint1.get();
    manager.add_next_level_endpoint(std::move(endpoint0));
    manager.add_next_level_endpoint(std::move(endpoint1));
    manager.start(
        &allocator,
        [&scheduler](WorkerCompletion completion) {
            scheduler.worker_done(std::move(completion));
        },
        [](WorkerDispatch) {}
    );
    ready_next.reset(manager.next_level_worker_ids());

    auto enqueue = [&](int32_t worker_id, RunId run_id) {
        TaskSlot slot = make_progress_slot(allocator, run_id, /*pipeline_slot=*/0, /*generation=*/run_id);
        TaskSlotState &state = *allocator.slot_state(slot);
        state.worker_type = WorkerType::NEXT_LEVEL;
        state.target_worker_ids.push_back(worker_id);
        state.state.store(TaskState::READY, std::memory_order_release);
        ready_next.push_single(worker_id, slot);
        return slot;
    };
    TaskSlot slot0 = enqueue(/*worker_id=*/0, /*run_id=*/81);
    TaskSlot slot1 = enqueue(/*worker_id=*/1, /*run_id=*/82);

    Scheduler::Config config;
    config.ring = &allocator;
    config.ready_sub_queue = &ready_sub;
    config.ready_next_level_queues = &ready_next;
    config.manager = &manager;
    config.enqueue_ready_cb = [&](TaskSlot slot) {
        TaskSlotState &state = *allocator.slot_state(slot);
        ready_next.push_single(state.target_worker_id(0), slot);
    };
    scheduler.start(config);

    ASSERT_TRUE(endpoint0_ptr->wait_submitted(1));
    ASSERT_TRUE(endpoint1_ptr->wait_submitted(1));
    WorkerDispatch dispatch0 = endpoint0_ptr->submitted().front();
    WorkerDispatch dispatch1 = endpoint1_ptr->submitted().front();
    endpoint0_ptr->emit(WorkerProgressKind::COMPLETED, dispatch0);
    endpoint1_ptr->emit(WorkerProgressKind::COMPLETED, dispatch1);

    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while ((allocator.slot_state(slot0)->state.load(std::memory_order_acquire) != TaskState::COMPLETED ||
            allocator.slot_state(slot1)->state.load(std::memory_order_acquire) != TaskState::COMPLETED) &&
           std::chrono::steady_clock::now() < deadline) {}
    EXPECT_EQ(allocator.slot_state(slot0)->state.load(std::memory_order_acquire), TaskState::COMPLETED);
    EXPECT_EQ(allocator.slot_state(slot1)->state.load(std::memory_order_acquire), TaskState::COMPLETED);
    EXPECT_EQ(endpoint0_ptr->progress_owner(), endpoint1_ptr->progress_owner());

    scheduler.request_stop();
    scheduler.stop();
    EXPECT_EQ(endpoint0_ptr->progress_owner(), endpoint1_ptr->progress_owner());
    EXPECT_FALSE(endpoint0_ptr->progress_owner_changed());
    EXPECT_FALSE(endpoint1_ptr->progress_owner_changed());
    manager.stop();
    allocator.shutdown();
}

TEST(WorkerManagerTest, SingleFrameSuccessorIsNotReportedAsStageable) {
    Ring allocator;
    allocator.init(/*heap_bytes=*/0);
    WorkerManager manager;
    manager.add_next_level_endpoint(std::make_unique<FakeEndpoint>(0));
    manager.start(&allocator, [](WorkerCompletion) {}, [](WorkerDispatch) {});
    NextLevelReadyQueues ready;
    ready.reset(manager.next_level_worker_ids());
    constexpr RunId successor_run = 17;
    ready.push_single(/*worker_id=*/0, successor_run, /*slot=*/3);

    EXPECT_FALSE(ready.singles_empty(successor_run));
    WorkerThread *worker = manager.get_worker_by_id(WorkerType::NEXT_LEVEL, 0);
    ASSERT_NE(worker, nullptr);
    EXPECT_FALSE(worker->can_stage());

    manager.stop();
    allocator.shutdown();
}

TEST(WorkerManagerTest, AcceptedEarlyActivationIsHandedOffOnceThroughPromotionAndReuse) {
    Ring allocator;
    allocator.init(/*heap_bytes=*/0);
    TaskSlot first = make_progress_slot(allocator, /*run_id=*/11, /*pipeline_slot=*/0, /*generation=*/1);
    TaskSlot second = make_progress_slot(allocator, /*run_id=*/12, /*pipeline_slot=*/1, /*generation=*/1);
    WorkerThread worker;
    auto endpoint = std::make_unique<DeterministicProgressEndpoint>();
    auto *endpoint_ptr = endpoint.get();
    worker.start(&allocator, [](WorkerCompletion) {}, [](WorkerDispatch) {}, std::move(endpoint));
    worker.dispatch(WorkerDispatch{first, 0});
    worker.dispatch_prepared(WorkerDispatch{second, 0});
    auto submitted = endpoint_ptr->submitted();
    ASSERT_EQ(submitted.size(), 2u);
    endpoint_ptr->emit_staged(submitted[1], WorkerPreparationDisposition::NATIVE_PREPARED);
    worker.progress();
    for (int tick = 0; tick < 32; ++tick) {
        (void)worker.authorize_staged_launch(12);
        worker.progress();
    }
    EXPECT_EQ(endpoint_ptr->activation_attempts(12), 1u);
    endpoint_ptr->emit(WorkerProgressKind::COMPLETED, submitted[0]);
    worker.progress();
    ASSERT_TRUE(worker.activate_prepared(12));
    worker.progress();
    EXPECT_EQ(endpoint_ptr->activation_attempts(12), 1u);
    endpoint_ptr->emit(WorkerProgressKind::COMPLETED, submitted[1]);
    worker.progress();

    TaskSlot reused = make_progress_slot(allocator, /*run_id=*/12, /*pipeline_slot=*/0, /*generation=*/2);
    worker.dispatch_prepared(WorkerDispatch{reused, 0});
    submitted = endpoint_ptr->submitted();
    ASSERT_EQ(submitted.size(), 3u);
    EXPECT_NE(submitted[1].dispatch_id, submitted[2].dispatch_id);
    endpoint_ptr->emit_staged(submitted[2], WorkerPreparationDisposition::NATIVE_PREPARED);
    worker.progress();
    EXPECT_TRUE(worker.authorize_staged_launch(12));
    worker.progress();
    EXPECT_EQ(endpoint_ptr->activation_attempts(12), 2u);
    ASSERT_TRUE(worker.activate_prepared(12));
    worker.progress();
    EXPECT_EQ(endpoint_ptr->activation_attempts(12), 2u);
    endpoint_ptr->emit(WorkerProgressKind::COMPLETED, submitted[2]);
    worker.progress();
    EXPECT_FALSE(worker.busy());
    worker.stop();
    allocator.shutdown();
}

TEST(WorkerManagerTest, DeclinedActivationRetriesUntilTheEndpointOwnsIt) {
    Ring allocator;
    allocator.init(/*heap_bytes=*/0);
    TaskSlot first = make_progress_slot(allocator, /*run_id=*/21, /*pipeline_slot=*/0, /*generation=*/1);
    TaskSlot second = make_progress_slot(allocator, /*run_id=*/22, /*pipeline_slot=*/1, /*generation=*/1);
    WorkerThread worker;
    auto endpoint = std::make_unique<DeterministicProgressEndpoint>();
    auto *endpoint_ptr = endpoint.get();
    endpoint_ptr->decline_next_activation_attempts(2);
    worker.start(&allocator, [](WorkerCompletion) {}, [](WorkerDispatch) {}, std::move(endpoint));
    worker.dispatch(WorkerDispatch{first, 0});
    worker.dispatch_prepared(WorkerDispatch{second, 0});
    const auto submitted = endpoint_ptr->submitted();
    ASSERT_EQ(submitted.size(), 2u);
    endpoint_ptr->emit_staged(submitted[1], WorkerPreparationDisposition::NATIVE_PREPARED);
    worker.progress();
    ASSERT_TRUE(worker.authorize_staged_launch(22));
    for (size_t attempts = 1; attempts <= 3; ++attempts) {
        worker.progress();
        EXPECT_EQ(endpoint_ptr->activation_attempts(22), attempts);
    }
    EXPECT_TRUE(endpoint_ptr->wait_activated(22, std::chrono::milliseconds(0)));
    for (int tick = 0; tick < 32; ++tick) {
        EXPECT_FALSE(worker.authorize_staged_launch(22));
        worker.progress();
    }
    EXPECT_EQ(endpoint_ptr->activation_attempts(22), 3u);
    for (const auto &dispatch : submitted) {
        endpoint_ptr->emit(WorkerProgressKind::COMPLETED, dispatch);
        worker.progress();
    }
    worker.stop();
    allocator.shutdown();
}

TEST(WorkerManagerTest, ActivationRequiresNativePreparationUnlessPromotedToTheFront) {
    for (bool native_promotion : {false, true}) {
        Ring allocator;
        allocator.init(/*heap_bytes=*/0);
        TaskSlot first = make_progress_slot(allocator, /*run_id=*/31, /*pipeline_slot=*/0, /*generation=*/1);
        TaskSlot second = make_progress_slot(allocator, /*run_id=*/32, /*pipeline_slot=*/1, /*generation=*/1);
        WorkerThread worker;
        auto endpoint = std::make_unique<DeterministicProgressEndpoint>();
        auto *endpoint_ptr = endpoint.get();
        worker.start(&allocator, [](WorkerCompletion) {}, [](WorkerDispatch) {}, std::move(endpoint));
        worker.dispatch(WorkerDispatch{first, 0});
        worker.dispatch_prepared(WorkerDispatch{second, 0});
        const auto submitted = endpoint_ptr->submitted();
        ASSERT_EQ(submitted.size(), 2u);
        EXPECT_FALSE(worker.authorize_staged_launch(32));
        endpoint_ptr->emit_staged(submitted[1], WorkerPreparationDisposition::VALIDATED_ONLY);
        worker.progress();
        EXPECT_FALSE(worker.authorize_staged_launch(32));
        worker.progress();
        EXPECT_EQ(endpoint_ptr->activation_attempts(32), 0u);
        if (native_promotion) {
            endpoint_ptr->emit_staged(submitted[1], WorkerPreparationDisposition::NATIVE_PREPARED);
            worker.progress();
            EXPECT_TRUE(worker.authorize_staged_launch(32));
            worker.progress();
            EXPECT_EQ(endpoint_ptr->activation_attempts(32), 1u);
        }
        endpoint_ptr->emit(WorkerProgressKind::COMPLETED, submitted[0]);
        worker.progress();
        EXPECT_TRUE(worker.activate_prepared(32));
        worker.progress();
        EXPECT_EQ(endpoint_ptr->activation_attempts(32), 1u);
        endpoint_ptr->emit(WorkerProgressKind::COMPLETED, submitted[1]);
        worker.progress();
        worker.stop();
        allocator.shutdown();
    }
}

TEST(WorkerManagerTest, WorkerThreadUsesOneProgressOwnerForActiveAndStagedLanes) {
    Ring allocator;
    allocator.init(/*heap_bytes=*/0);
    TaskSlot active_slot = make_progress_slot(allocator, /*run_id=*/11, /*pipeline_slot=*/0, /*generation=*/1);
    TaskSlot staged_slot = make_progress_slot(allocator, /*run_id=*/12, /*pipeline_slot=*/1, /*generation=*/1);
    ASSERT_NE(active_slot, INVALID_SLOT);
    ASSERT_NE(staged_slot, INVALID_SLOT);

    WorkerThread worker;
    auto endpoint = std::make_unique<DeterministicProgressEndpoint>();
    DeterministicProgressEndpoint *endpoint_ptr = endpoint.get();
    std::mutex callback_mu;
    std::condition_variable callback_cv;
    std::vector<WorkerDispatch> accepted;
    std::vector<WorkerCompletion> completed;
    worker.start(
        &allocator,
        [&](WorkerCompletion completion) {
            std::lock_guard<std::mutex> lk(callback_mu);
            completed.push_back(std::move(completion));
            callback_cv.notify_all();
        },
        [&](WorkerDispatch dispatch) {
            std::lock_guard<std::mutex> lk(callback_mu);
            accepted.push_back(dispatch);
            callback_cv.notify_all();
        },
        std::move(endpoint)
    );

    worker.dispatch(WorkerDispatch{active_slot, 0});
    worker.dispatch_prepared(WorkerDispatch{staged_slot, 0});
    EXPECT_TRUE(endpoint_ptr->wait_submitted(2));
    std::vector<WorkerDispatch> submitted = endpoint_ptr->submitted();
    ASSERT_EQ(submitted.size(), 2u);
    EXPECT_FALSE(submitted[0].prepare_only);
    EXPECT_TRUE(submitted[1].prepare_only);
    EXPECT_FALSE(worker.idle());
    EXPECT_FALSE(worker.can_stage());
    EXPECT_TRUE(worker.busy());

    endpoint_ptr->emit(WorkerProgressKind::ACCEPTED, submitted[0]);
    endpoint_ptr->emit(WorkerProgressKind::COMPLETED, submitted[0]);
    worker.progress();
    worker.progress();
    {
        std::unique_lock<std::mutex> lk(callback_mu);
        EXPECT_TRUE(callback_cv.wait_for(lk, std::chrono::seconds(3), [&] {
            return completed.size() >= 1;
        }));
    }
    EXPECT_TRUE(worker.idle());
    EXPECT_TRUE(worker.busy());
    EXPECT_TRUE(worker.activate_prepared(/*run_id=*/12));
    worker.progress();
    EXPECT_TRUE(endpoint_ptr->wait_activated(/*run_id=*/12));

    endpoint_ptr->emit(WorkerProgressKind::ACCEPTED, submitted[1]);
    endpoint_ptr->emit(WorkerProgressKind::COMPLETED, submitted[1]);
    worker.progress();
    worker.progress();
    {
        std::unique_lock<std::mutex> lk(callback_mu);
        EXPECT_TRUE(callback_cv.wait_for(lk, std::chrono::seconds(3), [&] {
            return accepted.size() == 2 && completed.size() == 2;
        }));
    }
    EXPECT_TRUE(worker.idle());
    EXPECT_FALSE(worker.busy());
    EXPECT_EQ(endpoint_ptr->max_concurrent_progress_calls(), 1);
    EXPECT_FALSE(endpoint_ptr->progress_owner_changed());
    worker.stop();
    allocator.shutdown();
}

TEST(WorkerManagerTest, DispatchAndCompletionEmitHostSpans) {
    ScopedHostSpanCapture host_span_capture;

    Ring allocator;
    allocator.init(/*heap_bytes=*/0);
    TaskSlot slot = make_progress_slot(allocator, /*run_id=*/73, /*pipeline_slot=*/0, /*generation=*/1);
    ASSERT_NE(slot, INVALID_SLOT);

    WorkerThread worker;
    auto endpoint = std::make_unique<DeterministicProgressEndpoint>();
    DeterministicProgressEndpoint *endpoint_ptr = endpoint.get();
    std::vector<WorkerCompletion> completed;
    worker.start(
        &allocator,
        [&](WorkerCompletion completion) {
            completed.push_back(std::move(completion));
        },
        [](WorkerDispatch) {}, std::move(endpoint)
    );

    worker.dispatch(WorkerDispatch{slot, 0});
    ASSERT_TRUE(endpoint_ptr->wait_submitted(1));
    EXPECT_TRUE(captured_host_span(simpler::host_trace::host_span_name(simpler::host_trace::HostSpan::Dispatch)));

    const WorkerDispatch submitted = endpoint_ptr->submitted().front();
    endpoint_ptr->emit(WorkerProgressKind::COMPLETED, submitted);
    worker.progress();
    ASSERT_EQ(completed.size(), 1u);
    EXPECT_TRUE(captured_host_span(simpler::host_trace::host_span_name(simpler::host_trace::HostSpan::Complete)));

    worker.stop();
    allocator.shutdown();
}

TEST(WorkerManagerTest, DisabledHostSpansSkipDispatchAndCompletionTraceWork) {
    ScopedHostSpanCapture host_span_capture(/*enabled=*/false);

    Ring allocator;
    allocator.init(/*heap_bytes=*/0);
    TaskSlot slot = make_progress_slot(allocator, /*run_id=*/73, /*pipeline_slot=*/0, /*generation=*/1);
    ASSERT_NE(slot, INVALID_SLOT);

    WorkerThread worker;
    auto endpoint = std::make_unique<DeterministicProgressEndpoint>();
    DeterministicProgressEndpoint *endpoint_ptr = endpoint.get();
    std::vector<WorkerCompletion> completed;
    worker.start(
        &allocator,
        [&](WorkerCompletion completion) {
            completed.push_back(std::move(completion));
        },
        [](WorkerDispatch) {}, std::move(endpoint)
    );

    const size_t caps_calls_before_dispatch = endpoint_ptr->caps_call_count();
    worker.dispatch(WorkerDispatch{slot, 0});
    ASSERT_TRUE(endpoint_ptr->wait_submitted(1));
    EXPECT_EQ(endpoint_ptr->caps_call_count(), caps_calls_before_dispatch + 1)
        << "disabled dispatch should query caps only for admission";

    const WorkerDispatch submitted = endpoint_ptr->submitted().front();
    endpoint_ptr->emit(WorkerProgressKind::COMPLETED, submitted);
    const size_t caps_calls_before_completion = endpoint_ptr->caps_call_count();
    worker.progress();
    ASSERT_EQ(completed.size(), 1u);
    EXPECT_EQ(endpoint_ptr->caps_call_count(), caps_calls_before_completion)
        << "disabled completion should not query caps for trace attributes";
    EXPECT_TRUE(captured_host_spans_empty());

    worker.stop();
    allocator.shutdown();
}

TEST(WorkerManagerTest, AdmissionRejectionsCompleteClaimedDispatchesWithoutThrowing) {
    Ring allocator;
    allocator.init(/*heap_bytes=*/0);
    TaskSlot active_slot = make_progress_slot(allocator, /*run_id=*/13, /*pipeline_slot=*/0, /*generation=*/1);
    TaskSlot capacity_rejected = make_progress_slot(allocator, /*run_id=*/14, /*pipeline_slot=*/1, /*generation=*/1);
    TaskSlot lane_rejected = make_progress_slot(allocator, /*run_id=*/15, /*pipeline_slot=*/1, /*generation=*/2);
    TaskSlot stopping_rejected = make_progress_slot(allocator, /*run_id=*/16, /*pipeline_slot=*/0, /*generation=*/2);
    ASSERT_NE(active_slot, INVALID_SLOT);
    ASSERT_NE(capacity_rejected, INVALID_SLOT);
    ASSERT_NE(lane_rejected, INVALID_SLOT);
    ASSERT_NE(stopping_rejected, INVALID_SLOT);

    WorkerThread worker;
    auto endpoint = std::make_unique<DeterministicProgressEndpoint>(/*worker_id=*/0, /*max_inflight_tasks=*/1);
    DeterministicProgressEndpoint *endpoint_ptr = endpoint.get();
    std::mutex callback_mu;
    std::condition_variable callback_cv;
    std::vector<WorkerDispatch> accepted;
    std::vector<WorkerCompletion> completed;
    worker.start(
        &allocator,
        [&](WorkerCompletion completion) {
            std::lock_guard<std::mutex> lk(callback_mu);
            completed.push_back(std::move(completion));
            callback_cv.notify_all();
        },
        [&](WorkerDispatch dispatch) {
            std::lock_guard<std::mutex> lk(callback_mu);
            accepted.push_back(dispatch);
            callback_cv.notify_all();
        },
        std::move(endpoint)
    );

    worker.dispatch(WorkerDispatch{active_slot, 0});
    ASSERT_TRUE(endpoint_ptr->wait_submitted(1));

    EXPECT_NO_THROW(worker.dispatch_prepared(WorkerDispatch{capacity_rejected, 0}));
    EXPECT_FALSE(worker.can_stage());
    EXPECT_NO_THROW(worker.dispatch(WorkerDispatch{lane_rejected, 0}));
    {
        std::unique_lock<std::mutex> lk(callback_mu);
        ASSERT_TRUE(callback_cv.wait_for(lk, std::chrono::seconds(3), [&] {
            return accepted.size() == 2 && completed.size() == 2;
        }));
        std::set<TaskSlot> accepted_slots;
        std::set<TaskSlot> completed_slots;
        for (const WorkerDispatch &dispatch : accepted) {
            accepted_slots.insert(dispatch.task_slot);
            EXPECT_EQ(dispatch.prepare_only, dispatch.task_slot == capacity_rejected);
        }
        for (const WorkerCompletion &completion : completed) {
            EXPECT_EQ(completion.outcome, EndpointOutcome::ENDPOINT_FAILURE);
            completed_slots.insert(completion.task_slot);
        }
        EXPECT_EQ(accepted_slots, (std::set<TaskSlot>{capacity_rejected, lane_rejected}));
        EXPECT_EQ(completed_slots, accepted_slots);
    }
    EXPECT_EQ(endpoint_ptr->submitted().size(), 1u);

    WorkerDispatch active = endpoint_ptr->submitted().front();
    endpoint_ptr->emit(WorkerProgressKind::ACCEPTED, active);
    endpoint_ptr->emit(WorkerProgressKind::COMPLETED, active);
    worker.progress();
    worker.progress();
    {
        std::unique_lock<std::mutex> lk(callback_mu);
        ASSERT_TRUE(callback_cv.wait_for(lk, std::chrono::seconds(3), [&] {
            return accepted.size() == 3 && completed.size() == 3;
        }));
    }
    worker.stop();

    EXPECT_NO_THROW(worker.dispatch(WorkerDispatch{stopping_rejected, 0}));
    {
        std::lock_guard<std::mutex> lk(callback_mu);
        ASSERT_EQ(accepted.size(), 4u);
        ASSERT_EQ(completed.size(), 4u);
        EXPECT_EQ(completed.back().outcome, EndpointOutcome::ENDPOINT_FAILURE);
        EXPECT_EQ(completed.back().task_slot, stopping_rejected);
    }
    allocator.shutdown();
}

TEST(WorkerManagerTest, StopLinearizesWithEndpointSubmission) {
    Ring allocator;
    allocator.init(/*heap_bytes=*/0);
    TaskSlot submitted_slot = make_progress_slot(allocator, /*run_id=*/17, /*pipeline_slot=*/0, /*generation=*/1);
    TaskSlot rejected_slot = make_progress_slot(allocator, /*run_id=*/18, /*pipeline_slot=*/0, /*generation=*/2);
    ASSERT_NE(submitted_slot, INVALID_SLOT);
    ASSERT_NE(rejected_slot, INVALID_SLOT);

    WorkerThread worker;
    auto endpoint = std::make_unique<DeterministicProgressEndpoint>(/*worker_id=*/0, /*max_inflight_tasks=*/1);
    DeterministicProgressEndpoint *endpoint_ptr = endpoint.get();
    endpoint_ptr->block_next_submit();
    std::mutex completion_mu;
    std::vector<WorkerCompletion> completed;
    worker.start(
        &allocator,
        [&](WorkerCompletion completion) {
            std::lock_guard<std::mutex> lk(completion_mu);
            completed.push_back(std::move(completion));
        },
        [](WorkerDispatch) {}, std::move(endpoint)
    );

    std::thread submitter([&] {
        worker.dispatch(WorkerDispatch{submitted_slot, 0});
    });
    ASSERT_TRUE(endpoint_ptr->wait_submit_entered());

    std::promise<void> stop_returned;
    std::future<void> stop_future = stop_returned.get_future();
    std::thread stopper([&] {
        worker.stop();
        stop_returned.set_value();
    });
    EXPECT_EQ(stop_future.wait_for(std::chrono::milliseconds(50)), std::future_status::timeout)
        << "stop must not linearize while endpoint publication is still in progress";

    endpoint_ptr->release_blocked_submit();
    submitter.join();
    ASSERT_EQ(stop_future.wait_for(std::chrono::seconds(3)), std::future_status::ready);
    stopper.join();
    ASSERT_TRUE(endpoint_ptr->wait_submitted(1));

    worker.dispatch(WorkerDispatch{rejected_slot, 0});
    EXPECT_EQ(endpoint_ptr->submitted().size(), 1u) << "nothing may publish after stop returns";

    worker.progress();
    worker.progress();
    {
        std::lock_guard<std::mutex> lk(completion_mu);
        EXPECT_EQ(completed.size(), 2u);
    }
    EXPECT_FALSE(worker.busy());
    allocator.shutdown();
}

TEST(WorkerManagerTest, StopBeforeProgressDoesNotActivatePreparedSuccessor) {
    Ring allocator;
    allocator.init(/*heap_bytes=*/0);
    TaskSlot active_slot = make_progress_slot(allocator, /*run_id=*/19, /*pipeline_slot=*/0, /*generation=*/1);
    TaskSlot staged_slot = make_progress_slot(allocator, /*run_id=*/20, /*pipeline_slot=*/1, /*generation=*/1);
    ASSERT_NE(active_slot, INVALID_SLOT);
    ASSERT_NE(staged_slot, INVALID_SLOT);

    WorkerThread worker;
    auto endpoint = std::make_unique<DeterministicProgressEndpoint>();
    DeterministicProgressEndpoint *endpoint_ptr = endpoint.get();
    std::vector<WorkerCompletion> completed;
    worker.start(
        &allocator,
        [&](WorkerCompletion completion) {
            completed.push_back(std::move(completion));
        },
        [](WorkerDispatch) {}, std::move(endpoint)
    );
    worker.dispatch(WorkerDispatch{active_slot, 0});
    worker.dispatch_prepared(WorkerDispatch{staged_slot, 0});
    ASSERT_TRUE(endpoint_ptr->wait_submitted(2));
    std::vector<WorkerDispatch> submitted = endpoint_ptr->submitted();
    endpoint_ptr->emit(WorkerProgressKind::COMPLETED, submitted[0]);
    worker.progress();
    ASSERT_TRUE(worker.activate_prepared(/*run_id=*/20));

    worker.stop();
    worker.progress();
    EXPECT_FALSE(endpoint_ptr->wait_activated(/*run_id=*/20, std::chrono::milliseconds(20)))
        << "stop must fence activation even after the staged lane moved to active";
    worker.progress();
    EXPECT_EQ(completed.size(), 2u);
    EXPECT_FALSE(worker.busy());
    allocator.shutdown();
}

TEST(WorkerManagerTest, SubmitExceptionQuiescesEndpointOwnedPublication) {
    Ring allocator;
    allocator.init(/*heap_bytes=*/0);
    TaskSlot slot = make_progress_slot(allocator, /*run_id=*/21, /*pipeline_slot=*/0, /*generation=*/1);
    ASSERT_NE(slot, INVALID_SLOT);

    WorkerThread worker;
    auto endpoint = std::make_unique<DeterministicProgressEndpoint>();
    DeterministicProgressEndpoint *endpoint_ptr = endpoint.get();
    endpoint_ptr->throw_after_next_submit_publication();
    std::vector<WorkerCompletion> completed;
    worker.start(
        &allocator,
        [&](WorkerCompletion completion) {
            completed.push_back(std::move(completion));
        },
        [](WorkerDispatch) {}, std::move(endpoint)
    );

    worker.dispatch(WorkerDispatch{slot, 0});
    EXPECT_TRUE(endpoint_ptr->wait_progress_error());
    EXPECT_TRUE(completed.empty()) << "endpoint-owned work must terminalize through endpoint progress";
    EXPECT_TRUE(worker.busy());

    worker.progress();
    ASSERT_EQ(completed.size(), 1u);
    EXPECT_EQ(completed[0].outcome, EndpointOutcome::ENDPOINT_FAILURE);
    EXPECT_FALSE(worker.busy());
    allocator.shutdown();
}

TEST(WorkerManagerTest, StopTerminalizesOutstandingProgress) {
    Ring allocator;
    allocator.init(/*heap_bytes=*/0);
    TaskSlot active_slot = make_progress_slot(allocator, /*run_id=*/51, /*pipeline_slot=*/0, /*generation=*/1);
    TaskSlot staged_slot = make_progress_slot(allocator, /*run_id=*/52, /*pipeline_slot=*/1, /*generation=*/1);
    ASSERT_NE(active_slot, INVALID_SLOT);
    ASSERT_NE(staged_slot, INVALID_SLOT);

    WorkerThread worker;
    auto endpoint = std::make_unique<DeterministicProgressEndpoint>();
    DeterministicProgressEndpoint *endpoint_ptr = endpoint.get();
    std::mutex completion_mu;
    std::condition_variable completion_cv;
    std::vector<WorkerCompletion> completed;
    worker.start(
        &allocator,
        [&](WorkerCompletion completion) {
            std::lock_guard<std::mutex> lk(completion_mu);
            completed.push_back(std::move(completion));
            completion_cv.notify_all();
        },
        [](WorkerDispatch) {}, std::move(endpoint)
    );
    worker.dispatch(WorkerDispatch{active_slot, 0});
    worker.dispatch_prepared(WorkerDispatch{staged_slot, 0});
    EXPECT_TRUE(endpoint_ptr->wait_submitted(2));

    worker.stop();
    worker.progress();
    EXPECT_TRUE(endpoint_ptr->wait_stop_requested());
    worker.progress();
    {
        std::lock_guard<std::mutex> lk(completion_mu);
        ASSERT_EQ(completed.size(), 2u);
        EXPECT_EQ(completed[0].outcome, EndpointOutcome::ENDPOINT_FAILURE);
        EXPECT_EQ(completed[1].outcome, EndpointOutcome::ENDPOINT_FAILURE);
    }
    EXPECT_FALSE(worker.busy());
    allocator.shutdown();
}

TEST(WorkerManagerTest, ProgressStopRepeatsUntilOutstandingWorkTerminalizes) {
    Ring allocator;
    allocator.init(/*heap_bytes=*/0);
    TaskSlot slot = make_progress_slot(allocator, /*run_id=*/53, /*pipeline_slot=*/0, /*generation=*/1);
    ASSERT_NE(slot, INVALID_SLOT);

    WorkerThread worker;
    auto endpoint = std::make_unique<DeterministicProgressEndpoint>();
    DeterministicProgressEndpoint *endpoint_ptr = endpoint.get();
    endpoint_ptr->terminalize_after_stop_request(2);
    std::mutex completion_mu;
    std::vector<WorkerCompletion> completed;
    worker.start(
        &allocator,
        [&](WorkerCompletion completion) {
            std::lock_guard<std::mutex> lk(completion_mu);
            completed.push_back(std::move(completion));
        },
        [](WorkerDispatch) {}, std::move(endpoint)
    );
    worker.dispatch(WorkerDispatch{slot, 0});
    EXPECT_TRUE(endpoint_ptr->wait_submitted(1));

    worker.stop();
    worker.progress();
    worker.progress();

    EXPECT_EQ(endpoint_ptr->stop_request_count(), 2u)
        << "the first stop request may be overwritten by an in-flight control completion";
    {
        std::lock_guard<std::mutex> lk(completion_mu);
        ASSERT_EQ(completed.size(), 1u);
        EXPECT_EQ(completed[0].outcome, EndpointOutcome::ENDPOINT_FAILURE);
    }
    EXPECT_FALSE(worker.busy());
    allocator.shutdown();
}

TEST(WorkerManagerTest, PollExceptionTerminalizesOutstandingProgressAndStopsTheDriver) {
    Ring allocator;
    allocator.init(/*heap_bytes=*/0);
    TaskSlot slot = make_progress_slot(allocator, /*run_id=*/54, /*pipeline_slot=*/0, /*generation=*/1);
    ASSERT_NE(slot, INVALID_SLOT);

    WorkerThread worker;
    auto endpoint = std::make_unique<DeterministicProgressEndpoint>();
    DeterministicProgressEndpoint *endpoint_ptr = endpoint.get();
    endpoint_ptr->throw_on_next_poll();
    std::mutex completion_mu;
    std::condition_variable completion_cv;
    std::vector<WorkerCompletion> completed;
    worker.start(
        &allocator,
        [&](WorkerCompletion completion) {
            std::lock_guard<std::mutex> lk(completion_mu);
            completed.push_back(std::move(completion));
            completion_cv.notify_all();
        },
        [](WorkerDispatch) {}, std::move(endpoint)
    );
    worker.dispatch(WorkerDispatch{slot, 0});
    EXPECT_TRUE(endpoint_ptr->wait_submitted(1));
    worker.progress();
    worker.progress();
    EXPECT_TRUE(endpoint_ptr->wait_progress_error());

    bool completion_ready = false;
    {
        std::unique_lock<std::mutex> lk(completion_mu);
        completion_ready = completion_cv.wait_for(lk, std::chrono::seconds(3), [&] {
            return completed.size() == 1;
        });
    }
    EXPECT_TRUE(completion_ready);
    if (!completion_ready) endpoint_ptr->force_stop_terminalization();

    worker.stop();

    EXPECT_EQ(endpoint_ptr->progress_error(), "poll_progress failed: injected poll failure");
    {
        std::lock_guard<std::mutex> lk(completion_mu);
        ASSERT_EQ(completed.size(), 1u);
        EXPECT_EQ(completed[0].outcome, EndpointOutcome::ENDPOINT_FAILURE);
    }
    EXPECT_FALSE(worker.busy());
    allocator.shutdown();
}

TEST(WorkerManagerTest, StopKeepsWorkerBusyUntilItsLastCompletionIsPublished) {
    Ring allocator;
    allocator.init(/*heap_bytes=*/0);
    TaskSlot slot = make_progress_slot(allocator, /*run_id=*/61, /*pipeline_slot=*/0, /*generation=*/1);
    ASSERT_NE(slot, INVALID_SLOT);
    allocator.slot_state(slot)->state.store(TaskState::RUNNING, std::memory_order_release);

    WorkerManager manager;
    auto endpoint = std::make_unique<DeterministicProgressEndpoint>();
    DeterministicProgressEndpoint *endpoint_ptr = endpoint.get();
    manager.add_next_level_endpoint(std::move(endpoint));
    Scheduler scheduler;
    std::promise<void> completion_entered;
    std::future<void> completion_entered_future = completion_entered.get_future();
    std::promise<void> allow_completion;
    std::shared_future<void> allow_completion_future = allow_completion.get_future().share();
    manager.start(
        &allocator,
        [&](WorkerCompletion completion) {
            completion_entered.set_value();
            allow_completion_future.wait();
            scheduler.worker_done(std::move(completion));
        },
        [](WorkerDispatch) {}
    );

    ReadyQueue ready_sub;
    NextLevelReadyQueues ready_next;
    ready_next.reset(manager.next_level_worker_ids());
    Scheduler::Config scheduler_config;
    scheduler_config.ring = &allocator;
    scheduler_config.ready_sub_queue = &ready_sub;
    scheduler_config.ready_next_level_queues = &ready_next;
    scheduler_config.manager = &manager;
    scheduler_config.enqueue_ready_cb = [](TaskSlot) {};
    scheduler.start(scheduler_config);

    WorkerThread *worker = manager.get_worker_by_id(WorkerType::NEXT_LEVEL, 0);
    ASSERT_NE(worker, nullptr);
    worker->dispatch(WorkerDispatch{slot, 0});
    ASSERT_TRUE(endpoint_ptr->wait_submitted(1));
    scheduler.request_stop();

    std::thread manager_stopper([&] {
        manager.stop_workers();
    });
    EXPECT_EQ(completion_entered_future.wait_for(std::chrono::seconds(3)), std::future_status::ready);

    std::promise<void> scheduler_stopped;
    std::future<void> scheduler_stopped_future = scheduler_stopped.get_future();
    std::thread scheduler_stopper([&] {
        scheduler.stop();
        scheduler_stopped.set_value();
    });
    EXPECT_EQ(scheduler_stopped_future.wait_for(std::chrono::milliseconds(50)), std::future_status::timeout)
        << "scheduler exited before the worker published its terminal completion";

    allow_completion.set_value();
    manager_stopper.join();
    scheduler_stopper.join();
    EXPECT_EQ(scheduler_stopped_future.wait_for(std::chrono::seconds(0)), std::future_status::ready);
    EXPECT_EQ(allocator.slot_state(slot)->state.load(std::memory_order_acquire), TaskState::FAILED);
    manager.stop();
    allocator.shutdown();
}

struct ProgressSchedulerFixture : public ::testing::Test {
    TensorMap tensor_map;
    Ring allocator;
    Scope scope;
    ReadyQueue ready_sub;
    NextLevelReadyQueues ready_next;
    Orchestrator orchestrator;
    WorkerManager manager;
    Scheduler scheduler;
    CallConfig config;
    DeterministicProgressEndpoint *endpoint0{nullptr};
    DeterministicProgressEndpoint *endpoint1{nullptr};
    std::vector<DeterministicProgressEndpoint *> endpoints;
    std::atomic<uint64_t> preparable_run_query_count{0};

    virtual uint32_t endpoint0_capacity() const { return 2; }
    virtual std::vector<uint32_t> endpoint_capacities() const { return {endpoint0_capacity(), 2}; }
    virtual uint32_t pipeline_depth() const { return 2; }

    void SetUp() override {
        allocator.init(/*heap_bytes=*/1ULL << 20);
        const std::vector<uint32_t> capacities = endpoint_capacities();
        for (size_t worker_id = 0; worker_id < capacities.size(); ++worker_id) {
            auto endpoint =
                std::make_unique<DeterministicProgressEndpoint>(static_cast<int32_t>(worker_id), capacities[worker_id]);
            endpoints.push_back(endpoint.get());
            manager.add_next_level_endpoint(std::move(endpoint));
        }
        ASSERT_GE(endpoints.size(), 2u);
        endpoint0 = endpoints[0];
        endpoint1 = endpoints[1];
        manager.start(
            &allocator,
            [this](WorkerCompletion completion) {
                scheduler.worker_done(std::move(completion));
            },
            [this](WorkerDispatch dispatch) {
                orchestrator.mark_task_accepted(dispatch.task_slot);
            }
        );
        ready_next.reset(manager.next_level_worker_ids());
        orchestrator.init(&tensor_map, &allocator, &scope, &ready_sub, &ready_next, &manager, [this] {
            scheduler.notify_ready();
        });
        orchestrator.configure_pipeline_depth(pipeline_depth());

        Scheduler::Config scheduler_config;
        scheduler_config.ring = &allocator;
        scheduler_config.ready_sub_queue = &ready_sub;
        scheduler_config.ready_next_level_queues = &ready_next;
        scheduler_config.manager = &manager;
        scheduler_config.enqueue_ready_cb = [this](TaskSlot task_slot) {
            orchestrator.enqueue_ready(task_slot);
        };
        scheduler_config.active_run_cb = [this] {
            return orchestrator.dispatchable_run_id();
        };
        scheduler_config.preparable_run_cb = [this] {
            preparable_run_query_count.fetch_add(1, std::memory_order_relaxed);
            return orchestrator.preparable_run_id();
        };
        if (pipeline_depth() > 2) {
            scheduler_config.preparable_runs_cb = [this] {
                preparable_run_query_count.fetch_add(1, std::memory_order_relaxed);
                return orchestrator.preparable_run_ids();
            };
        }
        scheduler_config.can_stage_run_on_worker_cb = [this](RunId run_id, int32_t worker_id) {
            return orchestrator.can_stage_run_on_worker(run_id, worker_id);
        };
        scheduler_config.on_consumed_cb = [this](TaskSlot task_slot) {
            orchestrator.on_consumed(task_slot);
        };
        scheduler_config.on_task_failed_cb = [this](TaskSlot task_slot, const std::string &message) {
            orchestrator.report_task_error(task_slot, message);
        };
        scheduler.start(scheduler_config);
    }

    bool wait_for_preparable_scan(uint64_t before) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (preparable_run_query_count.load() <= before) {
            if (std::chrono::steady_clock::now() >= deadline) return false;
            std::this_thread::yield();
        }
        std::scoped_lock lock(scheduler.loop_mutex());
        return true;
    }

    void TearDown() override {
        scheduler.request_stop();
        manager.stop_workers();
        scheduler.stop();
        manager.stop();
        allocator.shutdown();
    }
};

struct CapacityOneProgressSchedulerFixture : public ProgressSchedulerFixture {
    uint32_t endpoint0_capacity() const override { return 1; }
};

struct PartialStagingProgressSchedulerFixture : public ProgressSchedulerFixture {
    std::vector<uint32_t> endpoint_capacities() const override { return {2, 1, 2}; }
};

struct ThreeRunProgressSchedulerFixture : public ProgressSchedulerFixture {
    uint32_t endpoint0_capacity() const override { return 3; }
    uint32_t pipeline_depth() const override { return 3; }
};

TEST_F(ThreeRunProgressSchedulerFixture, ColdQueuePublishesThreeRunsInFifoOrder) {
    std::vector<RunId> runs;
    std::vector<SubmitResult> tasks;
    {
        std::scoped_lock lock(scheduler.loop_mutex());
        for (int index = 0; index < 3; ++index) {
            runs.push_back(orchestrator.begin_run());
            tasks.push_back(orchestrator.submit_next_level(
                C(91 + index), single_tensor_args(0x9100 + index * 0x100, TensorArgType::OUTPUT), config, 0
            ));
            orchestrator.close_run_submission(runs.back());
        }
    }

    ASSERT_TRUE(endpoint0->wait_submitted(3));
    const auto submitted = endpoint0->submitted();
    ASSERT_EQ(submitted.size(), 3u);
    for (size_t index = 0; index < submitted.size(); ++index) {
        EXPECT_EQ(submitted[index].task_slot, tasks[index].task_slot);
        EXPECT_EQ(submitted[index].prepare_only, index != 0);
        if (index != 0) EXPECT_LT(submitted[index - 1].dispatch_id, submitted[index].dispatch_id);
        endpoint0->emit(WorkerProgressKind::ACCEPTED, submitted[index]);
        endpoint0->emit(WorkerProgressKind::COMPLETED, submitted[index]);
        ASSERT_TRUE(orchestrator.wait_run_for(runs[index], 3.0));
        orchestrator.release_run(runs[index]);
    }
}

// The same three-run pipeline over a *real* mailbox endpoint and a real child loop, which is what
// gives it a bounded request-frame pool to saturate. `DeterministicProgressEndpoint` has no
// transport at all, so no fixture built on it can reach the state below.
TEST_F(ProgressSchedulerFixture, StagedSuccessorCannotOvertakePendingPredecessorOnSameEndpoint) {
    const RunId first_run = orchestrator.begin_run();
    const auto first =
        orchestrator.submit_next_level(C(93), single_tensor_args(0x9300, TensorArgType::OUTPUT), config, 0);
    auto tail_args = single_tensor_args(0x9400, TensorArgType::OUTPUT);
    tail_args.add_dep_wait(first);
    const auto tail = orchestrator.submit_next_level(C(94), tail_args, config, 0);
    orchestrator.close_run_submission(first_run);
    ASSERT_TRUE(endpoint0->wait_submitted(1));

    uint64_t before;
    RunId second_run;
    SubmitResult successor;
    {
        std::scoped_lock lock(scheduler.loop_mutex());
        before = preparable_run_query_count.load();
        second_run = orchestrator.begin_run();
        successor = orchestrator.submit_next_level(C(95), single_tensor_args(0x9500, TensorArgType::OUTPUT), config, 0);
        orchestrator.close_run_submission(second_run);
    }
    ASSERT_TRUE(wait_for_preparable_scan(before));
    {
        std::scoped_lock lock(scheduler.loop_mutex());
        EXPECT_EQ(endpoint0->submitted().size(), 1u);
        EXPECT_EQ(allocator.slot_state(tail.task_slot)->state.load(), TaskState::PENDING);
    }

    const auto first_dispatch = endpoint0->submitted().front();
    endpoint0->emit(WorkerProgressKind::ACCEPTED, first_dispatch);
    endpoint0->emit(WorkerProgressKind::COMPLETED, first_dispatch);
    ASSERT_TRUE(endpoint0->wait_submitted(3));
    const auto submitted = endpoint0->submitted();
    ASSERT_EQ(submitted.size(), 3u);
    EXPECT_EQ(submitted[1].task_slot, tail.task_slot);
    EXPECT_FALSE(submitted[1].prepare_only);
    EXPECT_EQ(submitted[2].task_slot, successor.task_slot);
    EXPECT_TRUE(submitted[2].prepare_only);
    EXPECT_LT(submitted[1].dispatch_id, submitted[2].dispatch_id);
    for (size_t index = 1; index < submitted.size(); ++index) {
        endpoint0->emit(WorkerProgressKind::ACCEPTED, submitted[index]);
        endpoint0->emit(WorkerProgressKind::COMPLETED, submitted[index]);
    }
    ASSERT_TRUE(orchestrator.wait_run_for(first_run, 3.0));
    ASSERT_TRUE(orchestrator.wait_run_for(second_run, 3.0));
    orchestrator.release_run(first_run);
    orchestrator.release_run(second_run);
}

TEST_F(ProgressSchedulerFixture, StagedSuccessorCannotOvertakePendingPredecessorGroup) {
    const RunId first_run = orchestrator.begin_run();
    const auto first =
        orchestrator.submit_next_level(C(96), single_tensor_args(0x9600, TensorArgType::OUTPUT), config, 0);
    auto group0 = single_tensor_args(0x9700, TensorArgType::OUTPUT);
    group0.add_dep_wait(first);
    const auto group = orchestrator.submit_next_level_group(
        C(97), {group0, single_tensor_args(0x9800, TensorArgType::OUTPUT)}, config, {0, 1}
    );
    orchestrator.close_run_submission(first_run);
    ASSERT_TRUE(endpoint0->wait_submitted(1));

    uint64_t before;
    RunId second_run;
    SubmitResult successor;
    {
        std::scoped_lock lock(scheduler.loop_mutex());
        before = preparable_run_query_count.load();
        second_run = orchestrator.begin_run();
        successor = orchestrator.submit_next_level(C(99), single_tensor_args(0x9900, TensorArgType::OUTPUT), config, 1);
        orchestrator.close_run_submission(second_run);
    }
    ASSERT_TRUE(wait_for_preparable_scan(before));
    EXPECT_TRUE(endpoint1->submitted().empty());

    const auto first_dispatch = endpoint0->submitted().front();
    endpoint0->emit(WorkerProgressKind::ACCEPTED, first_dispatch);
    endpoint0->emit(WorkerProgressKind::COMPLETED, first_dispatch);
    ASSERT_TRUE(endpoint0->wait_submitted(2));
    ASSERT_TRUE(endpoint1->wait_submitted(2));
    const auto worker0 = endpoint0->submitted();
    const auto worker1 = endpoint1->submitted();
    EXPECT_EQ(worker0.back().task_slot, group.task_slot);
    EXPECT_EQ(worker1[0].task_slot, group.task_slot);
    EXPECT_FALSE(worker1[0].prepare_only);
    EXPECT_EQ(worker1[1].task_slot, successor.task_slot);
    EXPECT_TRUE(worker1[1].prepare_only);
    EXPECT_LT(worker1[0].dispatch_id, worker1[1].dispatch_id);
    endpoint0->emit(WorkerProgressKind::ACCEPTED, worker0.back());
    endpoint0->emit(WorkerProgressKind::COMPLETED, worker0.back());
    for (const auto &dispatch : worker1) {
        endpoint1->emit(WorkerProgressKind::ACCEPTED, dispatch);
        endpoint1->emit(WorkerProgressKind::COMPLETED, dispatch);
    }
    ASSERT_TRUE(orchestrator.wait_run_for(first_run, 3.0));
    ASSERT_TRUE(orchestrator.wait_run_for(second_run, 3.0));
    orchestrator.release_run(first_run);
    orchestrator.release_run(second_run);
}

TEST_F(ProgressSchedulerFixture, GroupSubmitReportsNoSingleWorkerAndNoSingleIndex) {
    ScopedHostSpanCapture host_span_capture;

    RunId run = orchestrator.begin_run();
    SubmitResult group = orchestrator.submit_next_level_group(
        C(9), {single_tensor_args(0x9000, TensorArgType::OUTPUT), single_tensor_args(0xA000, TensorArgType::OUTPUT)},
        config, {0, 1}
    );
    orchestrator.close_run_submission(run);

    ASSERT_TRUE(captured_host_span(simpler::host_trace::host_span_name(simpler::host_trace::HostSpan::Submit)));
    std::ostringstream expected;
    expected << "run_id=" << run << " task_slot=" << group.task_slot << " group_index=-1 group_size=2 role=facade";
    EXPECT_EQ(
        captured_host_span_attrs(simpler::host_trace::host_span_name(simpler::host_trace::HostSpan::Submit)),
        expected.str()
    );
}

TEST_F(ProgressSchedulerFixture, SuccessorStagesButActivatesOnlyAfterFifoPromotion) {
    RunId first_run = orchestrator.begin_run();
    SubmitResult first =
        orchestrator.submit_next_level(C(1), single_tensor_args(0x1000, TensorArgType::OUTPUT), config, 0);
    orchestrator.close_run_submission(first_run);
    // Pin the production ordering: the predecessor is already active before
    // closing the successor publishes the edge that makes it preparable.
    ASSERT_TRUE(endpoint0->wait_submitted(1));
    RunId second_run = orchestrator.begin_run();
    SubmitResult second =
        orchestrator.submit_next_level(C(2), single_tensor_args(0x2000, TensorArgType::OUTPUT), config, 0);
    orchestrator.close_run_submission(second_run);

    EXPECT_TRUE(endpoint0->wait_submitted(2));
    std::vector<WorkerDispatch> submitted = endpoint0->submitted();
    ASSERT_EQ(submitted.size(), 2u);
    auto first_dispatch = std::find_if(submitted.begin(), submitted.end(), [&](const WorkerDispatch &dispatch) {
        return dispatch.task_slot == first.task_slot;
    });
    auto second_dispatch = std::find_if(submitted.begin(), submitted.end(), [&](const WorkerDispatch &dispatch) {
        return dispatch.task_slot == second.task_slot;
    });
    ASSERT_NE(first_dispatch, submitted.end());
    ASSERT_NE(second_dispatch, submitted.end());
    EXPECT_FALSE(first_dispatch->prepare_only);
    EXPECT_TRUE(second_dispatch->prepare_only);
    EXPECT_EQ(orchestrator.active_run_id(), first_run);
    EXPECT_EQ(orchestrator.preparable_run_id(), second_run);

    // Deliver staging before the predecessor's completion. Endpoint progress
    // services requested activations before polling the next event.
    endpoint0->emit_staged(*second_dispatch, WorkerPreparationDisposition::NATIVE_PREPARED);
    endpoint0->emit(WorkerProgressKind::ACCEPTED, *first_dispatch);
    endpoint0->emit(WorkerProgressKind::COMPLETED, *first_dispatch);
    EXPECT_TRUE(endpoint0->wait_activated(second_run));
    EXPECT_FALSE(endpoint0->activation_while_older_run_outstanding(second_run));
    EXPECT_EQ(orchestrator.active_run_id(), second_run);

    endpoint0->emit(WorkerProgressKind::ACCEPTED, *second_dispatch);
    endpoint0->emit(WorkerProgressKind::COMPLETED, *second_dispatch);
    EXPECT_TRUE(orchestrator.wait_run_for(first_run, 3.0));
    EXPECT_TRUE(orchestrator.wait_run_for(second_run, 3.0));
    if (orchestrator.run_done(first_run)) orchestrator.release_run(first_run);
    if (orchestrator.run_done(second_run)) orchestrator.release_run(second_run);
}

TEST_F(ProgressSchedulerFixture, PreparedSuccessorStagesEveryEligibleWorker) {
    const RunId first_run = orchestrator.begin_run();
    const SubmitResult first =
        orchestrator.submit_next_level(C(21), single_tensor_args(0x2100, TensorArgType::OUTPUT), config, 0);
    orchestrator.close_run_submission(first_run);
    ASSERT_TRUE(endpoint0->wait_submitted(1));

    const RunId second_run = orchestrator.begin_run();
    const SubmitResult worker0 =
        orchestrator.submit_next_level(C(22), single_tensor_args(0x2200, TensorArgType::OUTPUT), config, 0);
    const SubmitResult worker1 =
        orchestrator.submit_next_level(C(23), single_tensor_args(0x2300, TensorArgType::OUTPUT), config, 1);
    orchestrator.close_run_submission(second_run);

    ASSERT_TRUE(endpoint0->wait_submitted(2));
    ASSERT_TRUE(endpoint1->wait_submitted(1));
    const std::vector<WorkerDispatch> worker0_submitted = endpoint0->submitted();
    const std::vector<WorkerDispatch> worker1_submitted = endpoint1->submitted();
    ASSERT_EQ(worker0_submitted.size(), 2u);
    ASSERT_EQ(worker1_submitted.size(), 1u);
    EXPECT_EQ(worker0_submitted[0].task_slot, first.task_slot);
    EXPECT_FALSE(worker0_submitted[0].prepare_only);
    EXPECT_EQ(worker0_submitted[1].task_slot, worker0.task_slot);
    EXPECT_TRUE(worker0_submitted[1].prepare_only);
    EXPECT_EQ(worker1_submitted[0].task_slot, worker1.task_slot);
    EXPECT_TRUE(worker1_submitted[0].prepare_only);
    EXPECT_EQ(orchestrator.active_run_id(), first_run);

    endpoint0->emit(WorkerProgressKind::ACCEPTED, worker0_submitted[0]);
    endpoint0->emit(WorkerProgressKind::COMPLETED, worker0_submitted[0]);
    ASSERT_TRUE(endpoint0->wait_activated(second_run));
    ASSERT_TRUE(endpoint1->wait_activated(second_run));

    endpoint0->emit(WorkerProgressKind::ACCEPTED, worker0_submitted[1]);
    endpoint1->emit(WorkerProgressKind::ACCEPTED, worker1_submitted[0]);
    endpoint0->emit(WorkerProgressKind::COMPLETED, worker0_submitted[1]);
    endpoint1->emit(WorkerProgressKind::COMPLETED, worker1_submitted[0]);
    ASSERT_TRUE(orchestrator.wait_run_for(first_run, 3.0));
    ASSERT_TRUE(orchestrator.wait_run_for(second_run, 3.0));
    orchestrator.release_run(first_run);
    orchestrator.release_run(second_run);
}

TEST_F(PartialStagingProgressSchedulerFixture, UnstageableWorkerDoesNotBlockLaterEligibleWorker) {
    DeterministicProgressEndpoint *endpoint2 = endpoints[2];
    const RunId first_run = orchestrator.begin_run();
    const SubmitResult first =
        orchestrator.submit_next_level(C(24), single_tensor_args(0x2400, TensorArgType::OUTPUT), config, 1);
    orchestrator.close_run_submission(first_run);
    ASSERT_TRUE(endpoint1->wait_submitted(1));

    const RunId second_run = orchestrator.begin_run();
    const SubmitResult worker0 =
        orchestrator.submit_next_level(C(25), single_tensor_args(0x2500, TensorArgType::OUTPUT), config, 0);
    const SubmitResult worker1 =
        orchestrator.submit_next_level(C(26), single_tensor_args(0x2600, TensorArgType::OUTPUT), config, 1);
    const SubmitResult worker2 =
        orchestrator.submit_next_level(C(27), single_tensor_args(0x2700, TensorArgType::OUTPUT), config, 2);
    orchestrator.close_run_submission(second_run);

    ASSERT_TRUE(endpoint0->wait_submitted(1));
    ASSERT_TRUE(endpoint2->wait_submitted(1));
    ASSERT_EQ(endpoint1->submitted().size(), 1u);
    const WorkerDispatch worker0_dispatch = endpoint0->submitted().front();
    const WorkerDispatch worker2_dispatch = endpoint2->submitted().front();
    EXPECT_EQ(worker0_dispatch.task_slot, worker0.task_slot);
    EXPECT_TRUE(worker0_dispatch.prepare_only);
    EXPECT_EQ(worker2_dispatch.task_slot, worker2.task_slot);
    EXPECT_TRUE(worker2_dispatch.prepare_only);
    EXPECT_EQ(orchestrator.active_run_id(), first_run);

    const WorkerDispatch first_dispatch = endpoint1->submitted().front();
    EXPECT_EQ(first_dispatch.task_slot, first.task_slot);
    endpoint1->emit(WorkerProgressKind::ACCEPTED, first_dispatch);
    endpoint1->emit(WorkerProgressKind::COMPLETED, first_dispatch);

    ASSERT_TRUE(endpoint0->wait_activated(second_run));
    ASSERT_TRUE(endpoint2->wait_activated(second_run));
    ASSERT_TRUE(endpoint1->wait_submitted(2));
    const WorkerDispatch worker1_dispatch = endpoint1->submitted().back();
    EXPECT_EQ(worker1_dispatch.task_slot, worker1.task_slot);
    EXPECT_FALSE(worker1_dispatch.prepare_only);

    endpoint0->emit(WorkerProgressKind::ACCEPTED, worker0_dispatch);
    endpoint1->emit(WorkerProgressKind::ACCEPTED, worker1_dispatch);
    endpoint2->emit(WorkerProgressKind::ACCEPTED, worker2_dispatch);
    endpoint0->emit(WorkerProgressKind::COMPLETED, worker0_dispatch);
    endpoint1->emit(WorkerProgressKind::COMPLETED, worker1_dispatch);
    endpoint2->emit(WorkerProgressKind::COMPLETED, worker2_dispatch);
    ASSERT_TRUE(orchestrator.wait_run_for(first_run, 3.0));
    ASSERT_TRUE(orchestrator.wait_run_for(second_run, 3.0));
    EXPECT_FALSE(orchestrator.run_failed(second_run));
    orchestrator.release_run(first_run);
    orchestrator.release_run(second_run);
}

TEST_F(ProgressSchedulerFixture, ReadySuccessorCannotExecuteBeforePendingPredecessorTail) {
    auto wait_for_activation_progress = [this] {
        for (int pass = 0; pass < 2; ++pass) {
            const uint64_t before = scheduler.dispatch_round_count();
            scheduler.notify_ready();
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
            while (scheduler.dispatch_round_count() <= before) {
                if (std::chrono::steady_clock::now() >= deadline) return false;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            // Dispatch requests activation; the following loop's progress
            // delivers it. The mutex brackets each entire dispatch pass.
            std::scoped_lock lock(scheduler.loop_mutex());
        }
        return true;
    };
    const RunId first_run = orchestrator.begin_run();
    const auto first =
        orchestrator.submit_next_level(C(81), single_tensor_args(0x8100, TensorArgType::OUTPUT), config, 0);
    auto tail_args = single_tensor_args(0x8200, TensorArgType::OUTPUT);
    tail_args.add_dep_wait(first);
    const auto tail = orchestrator.submit_next_level(C(82), tail_args, config, 0);
    orchestrator.close_run_submission(first_run);
    ASSERT_TRUE(endpoint0->wait_submitted(1));
    EXPECT_EQ(allocator.slot_state(tail.task_slot)->state.load(), TaskState::PENDING);

    const RunId second_run = orchestrator.begin_run();
    const auto successor =
        orchestrator.submit_next_level(C(83), single_tensor_args(0x8200, TensorArgType::INPUT), config, 1);
    orchestrator.close_run_submission(second_run);
    ASSERT_TRUE(endpoint1->wait_submitted(1));
    const auto staged = endpoint1->submitted().front();
    EXPECT_EQ(staged.task_slot, successor.task_slot);
    ASSERT_TRUE(staged.prepare_only);
    ASSERT_TRUE(wait_for_activation_progress());
    EXPECT_EQ(orchestrator.dispatchable_run_id(), first_run);
    EXPECT_FALSE(endpoint1->wait_activated(second_run, std::chrono::milliseconds(0)));

    const auto first_dispatch = endpoint0->submitted().front();
    EXPECT_EQ(first_dispatch.task_slot, first.task_slot);
    endpoint0->emit(WorkerProgressKind::ACCEPTED, first_dispatch);
    endpoint0->emit(WorkerProgressKind::COMPLETED, first_dispatch);
    ASSERT_TRUE(endpoint0->wait_submitted(2));
    const auto tail_dispatch = endpoint0->submitted().back();
    EXPECT_EQ(tail_dispatch.task_slot, tail.task_slot);
    EXPECT_FALSE(tail_dispatch.prepare_only);
    endpoint0->emit(WorkerProgressKind::ACCEPTED, tail_dispatch);
    ASSERT_TRUE(wait_for_activation_progress());
    ASSERT_TRUE(orchestrator.run_accepted(first_run));
    EXPECT_FALSE(orchestrator.run_done(first_run));
    EXPECT_EQ(orchestrator.dispatchable_run_id(), first_run);
    EXPECT_FALSE(endpoint1->wait_activated(second_run, std::chrono::milliseconds(0)));

    endpoint0->emit(WorkerProgressKind::COMPLETED, tail_dispatch);
    ASSERT_TRUE(endpoint1->wait_activated(second_run));
    EXPECT_TRUE(orchestrator.run_done(first_run));
    EXPECT_EQ(orchestrator.dispatchable_run_id(), second_run);
    endpoint1->emit(WorkerProgressKind::ACCEPTED, staged);
    endpoint1->emit(WorkerProgressKind::COMPLETED, staged);
    ASSERT_TRUE(orchestrator.wait_run_for(second_run, 3.0));
    EXPECT_FALSE(orchestrator.run_failed(first_run));
    EXPECT_FALSE(orchestrator.run_failed(second_run));
    orchestrator.release_run(first_run);
    orchestrator.release_run(second_run);
}

// A diagnostics config once took the active FIFO lane instead of the prepared
// one, because collector setup wrote runner-global state during preparation.
// That state is now built and reset under the execution claim, so a diagnostic
// successor stages like any other. Nothing user-visible reports the difference —
// the run still completes and its artifacts still land — so without this the
// special case could come back unnoticed.
TEST_F(ProgressSchedulerFixture, DiagnosticSuccessorStagesLikeAnyOther) {
    RunId first_run = orchestrator.begin_run();
    SubmitResult first =
        orchestrator.submit_next_level(C(1), single_tensor_args(0x1100, TensorArgType::OUTPUT), config, 0);
    orchestrator.close_run_submission(first_run);
    ASSERT_TRUE(endpoint0->wait_submitted(1));

    CallConfig diagnostic_config;
    diagnostic_config.enable_dump_args = 1;
    std::snprintf(
        diagnostic_config.output_prefix, sizeof(diagnostic_config.output_prefix), "%s",
        "/tmp/simpler-diagnostic-successor"
    );
    RunId second_run = orchestrator.begin_run();
    SubmitResult second =
        orchestrator.submit_next_level(C(2), single_tensor_args(0x2200, TensorArgType::OUTPUT), diagnostic_config, 0);
    orchestrator.close_run_submission(second_run);

    ASSERT_TRUE(endpoint0->wait_submitted(2));
    std::vector<WorkerDispatch> submitted = endpoint0->submitted();
    ASSERT_EQ(submitted.size(), 2u);
    auto first_dispatch = std::find_if(submitted.begin(), submitted.end(), [&](const WorkerDispatch &dispatch) {
        return dispatch.task_slot == first.task_slot;
    });
    auto second_dispatch = std::find_if(submitted.begin(), submitted.end(), [&](const WorkerDispatch &dispatch) {
        return dispatch.task_slot == second.task_slot;
    });
    ASSERT_NE(first_dispatch, submitted.end());
    ASSERT_NE(second_dispatch, submitted.end());
    EXPECT_FALSE(first_dispatch->prepare_only);
    EXPECT_TRUE(second_dispatch->prepare_only);
    EXPECT_EQ(orchestrator.active_run_id(), first_run);
    EXPECT_EQ(orchestrator.preparable_run_id(), second_run);

    endpoint0->emit(WorkerProgressKind::ACCEPTED, *first_dispatch);
    endpoint0->emit(WorkerProgressKind::COMPLETED, *first_dispatch);
    ASSERT_TRUE(endpoint0->wait_activated(second_run));
    endpoint0->emit(WorkerProgressKind::ACCEPTED, *second_dispatch);
    endpoint0->emit(WorkerProgressKind::COMPLETED, *second_dispatch);
    EXPECT_TRUE(orchestrator.wait_run_for(first_run, 3.0));
    EXPECT_TRUE(orchestrator.wait_run_for(second_run, 3.0));
    if (orchestrator.run_done(first_run)) orchestrator.release_run(first_run);
    if (orchestrator.run_done(second_run)) orchestrator.release_run(second_run);
}

TEST_F(ProgressSchedulerFixture, ActivatedRunReleasesTheStagingLaneForItsSuccessor) {
    RunId first_run = orchestrator.begin_run();
    SubmitResult first =
        orchestrator.submit_next_level(C(7), single_tensor_args(0x8000, TensorArgType::OUTPUT), config, 0);
    orchestrator.close_run_submission(first_run);
    RunId second_run = orchestrator.begin_run();
    SubmitResult second =
        orchestrator.submit_next_level(C(8), single_tensor_args(0x9000, TensorArgType::OUTPUT), config, 0);
    orchestrator.close_run_submission(second_run);

    ASSERT_TRUE(endpoint0->wait_submitted(2));
    std::vector<WorkerDispatch> submitted = endpoint0->submitted();
    auto first_dispatch = std::find_if(submitted.begin(), submitted.end(), [&](const WorkerDispatch &dispatch) {
        return dispatch.task_slot == first.task_slot;
    });
    auto second_dispatch = std::find_if(submitted.begin(), submitted.end(), [&](const WorkerDispatch &dispatch) {
        return dispatch.task_slot == second.task_slot;
    });
    ASSERT_NE(first_dispatch, submitted.end());
    ASSERT_NE(second_dispatch, submitted.end());
    const WorkerDispatch first_dispatch_copy = *first_dispatch;
    const WorkerDispatch second_dispatch_copy = *second_dispatch;
    endpoint0->emit(WorkerProgressKind::ACCEPTED, first_dispatch_copy);
    endpoint0->emit(WorkerProgressKind::COMPLETED, first_dispatch_copy);
    ASSERT_TRUE(endpoint0->wait_activated(second_run));
    ASSERT_TRUE(orchestrator.wait_run_for(first_run, 3.0));

    RunId third_run = orchestrator.begin_run();
    SubmitResult third =
        orchestrator.submit_next_level(C(9), single_tensor_args(0xA000, TensorArgType::OUTPUT), config, 0);
    orchestrator.close_run_submission(third_run);
    ASSERT_TRUE(endpoint0->wait_submitted(3));
    submitted = endpoint0->submitted();
    auto third_dispatch = std::find_if(submitted.begin(), submitted.end(), [&](const WorkerDispatch &dispatch) {
        return dispatch.task_slot == third.task_slot;
    });
    ASSERT_NE(third_dispatch, submitted.end());
    EXPECT_TRUE(third_dispatch->prepare_only);
    EXPECT_FALSE(endpoint0->wait_activated(third_run, std::chrono::milliseconds(20)));

    endpoint0->emit(WorkerProgressKind::ACCEPTED, second_dispatch_copy);
    endpoint0->emit(WorkerProgressKind::COMPLETED, second_dispatch_copy);
    ASSERT_TRUE(endpoint0->wait_activated(third_run));
    endpoint0->emit(WorkerProgressKind::ACCEPTED, *third_dispatch);
    endpoint0->emit(WorkerProgressKind::COMPLETED, *third_dispatch);

    EXPECT_TRUE(orchestrator.wait_run_for(second_run, 3.0));
    EXPECT_TRUE(orchestrator.wait_run_for(third_run, 3.0));
    if (orchestrator.run_done(first_run)) orchestrator.release_run(first_run);
    if (orchestrator.run_done(second_run)) orchestrator.release_run(second_run);
    if (orchestrator.run_done(third_run)) orchestrator.release_run(third_run);
}

TEST_F(CapacityOneProgressSchedulerFixture, CapacityShortageFallsBackToOrdinarySuccessorDispatch) {
    const RunId first_run = orchestrator.begin_run();
    orchestrator.submit_next_level(C(5), single_tensor_args(0x6000, TensorArgType::OUTPUT), config, 0);
    orchestrator.close_run_submission(first_run);
    ASSERT_TRUE(endpoint0->wait_submitted(1));

    const RunId second_run = orchestrator.begin_run();
    const SubmitResult second =
        orchestrator.submit_next_level(C(6), single_tensor_args(0x7000, TensorArgType::OUTPUT), config, 0);
    orchestrator.close_run_submission(second_run);

    uint64_t rounds_before_fence = 0;
    {
        std::scoped_lock lock(scheduler.loop_mutex());
        rounds_before_fence = scheduler.dispatch_round_count();
        scheduler.notify_ready();
    }
    const auto scan_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (scheduler.dispatch_round_count() < rounds_before_fence + 2 &&
           std::chrono::steady_clock::now() < scan_deadline) {
        std::this_thread::yield();
    }
    { std::scoped_lock lock(scheduler.loop_mutex()); }
    ASSERT_GE(scheduler.dispatch_round_count(), rounds_before_fence + 2);
    ASSERT_FALSE(orchestrator.run_failed(second_run));
    ASSERT_EQ(endpoint0->submitted().size(), 1u);
    const uint64_t preparable_queries_after_fence = preparable_run_query_count.load(std::memory_order_relaxed);
    ASSERT_GT(preparable_queries_after_fence, 0u);

    const uint64_t rounds_before_spin = scheduler.dispatch_round_count();
    const auto spin_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (scheduler.dispatch_round_count() < rounds_before_spin + 100 &&
           std::chrono::steady_clock::now() < spin_deadline) {
        std::this_thread::yield();
    }
    { std::scoped_lock lock(scheduler.loop_mutex()); }
    EXPECT_GE(scheduler.dispatch_round_count(), rounds_before_spin + 100);
    EXPECT_FALSE(orchestrator.run_failed(second_run));
    EXPECT_EQ(endpoint0->submitted().size(), 1u)
        << "busy-loop iterations must not repeatedly claim an unstageable successor";
    EXPECT_EQ(preparable_run_query_count.load(std::memory_order_relaxed), preparable_queries_after_fence)
        << "busy-loop iterations without a state change must not repeat the prepared-worker scan";

    const WorkerDispatch first_dispatch = endpoint0->submitted().front();
    endpoint0->emit(WorkerProgressKind::ACCEPTED, first_dispatch);
    endpoint0->emit(WorkerProgressKind::COMPLETED, first_dispatch);
    ASSERT_TRUE(endpoint0->wait_submitted(2));
    { std::scoped_lock lock(scheduler.loop_mutex()); }
    EXPECT_GT(preparable_run_query_count.load(std::memory_order_relaxed), preparable_queries_after_fence)
        << "a completion must trigger another prepared-worker scan";
    const WorkerDispatch second_dispatch = endpoint0->submitted().back();
    EXPECT_EQ(second_dispatch.task_slot, second.task_slot);
    EXPECT_FALSE(second_dispatch.prepare_only);
    endpoint0->emit(WorkerProgressKind::ACCEPTED, second_dispatch);
    endpoint0->emit(WorkerProgressKind::COMPLETED, second_dispatch);

    ASSERT_TRUE(orchestrator.wait_run_for(first_run, 3.0));
    ASSERT_TRUE(orchestrator.wait_run_for(second_run, 3.0));
    EXPECT_FALSE(orchestrator.run_failed(second_run));
    EXPECT_TRUE(scheduler.running());
    orchestrator.release_run(first_run);
    orchestrator.release_run(second_run);
}

TEST_F(ProgressSchedulerFixture, PreparedSuccessorGroupRemainsQueuedUntilPromotion) {
    RunId first_run = orchestrator.begin_run();
    orchestrator.submit_next_level(C(3), single_tensor_args(0x3000, TensorArgType::OUTPUT), config, 0);
    orchestrator.close_run_submission(first_run);
    RunId second_run = orchestrator.begin_run();
    orchestrator.submit_next_level_group(
        C(4), {single_tensor_args(0x4000, TensorArgType::OUTPUT), single_tensor_args(0x5000, TensorArgType::OUTPUT)},
        config, {0, 1}
    );
    orchestrator.close_run_submission(second_run);

    EXPECT_TRUE(endpoint0->wait_submitted(1));
    EXPECT_TRUE(ready_next.singles_empty(second_run));
    EXPECT_FALSE(ready_next.groups_empty(second_run));
    EXPECT_FALSE(manager.has_staged_run(second_run));
    EXPECT_TRUE(endpoint1->submitted().empty());
    std::vector<WorkerDispatch> first_submissions = endpoint0->submitted();
    ASSERT_EQ(first_submissions.size(), 1u);

    endpoint0->emit(WorkerProgressKind::ACCEPTED, first_submissions[0]);
    endpoint0->emit(WorkerProgressKind::COMPLETED, first_submissions[0]);
    EXPECT_TRUE(endpoint0->wait_submitted(2));
    EXPECT_TRUE(endpoint1->wait_submitted(1));
    std::vector<WorkerDispatch> worker0_submissions = endpoint0->submitted();
    std::vector<WorkerDispatch> worker1_submissions = endpoint1->submitted();
    ASSERT_EQ(worker0_submissions.size(), 2u);
    ASSERT_EQ(worker1_submissions.size(), 1u);
    EXPECT_FALSE(worker0_submissions[1].prepare_only);
    EXPECT_FALSE(worker1_submissions[0].prepare_only);
    EXPECT_EQ(orchestrator.active_run_id(), second_run);
    EXPECT_EQ(orchestrator.preparable_run_id(), INVALID_RUN_ID);

    endpoint0->emit(WorkerProgressKind::ACCEPTED, worker0_submissions[1]);
    endpoint1->emit(WorkerProgressKind::ACCEPTED, worker1_submissions[0]);
    endpoint0->emit(WorkerProgressKind::COMPLETED, worker0_submissions[1]);
    endpoint1->emit(WorkerProgressKind::COMPLETED, worker1_submissions[0]);
    EXPECT_TRUE(orchestrator.wait_run_for(first_run, 3.0));
    EXPECT_TRUE(orchestrator.wait_run_for(second_run, 3.0));
    if (orchestrator.run_done(first_run)) orchestrator.release_run(first_run);
    if (orchestrator.run_done(second_run)) orchestrator.release_run(second_run);
}

TEST_F(ProgressSchedulerFixture, PreparedSuccessorSingleCannotBypassItsReadyGroup) {
    RunId first_run = orchestrator.begin_run();
    SubmitResult first =
        orchestrator.submit_next_level(C(10), single_tensor_args(0xB000, TensorArgType::OUTPUT), config, 0);
    orchestrator.close_run_submission(first_run);

    RunId second_run = orchestrator.begin_run();
    SubmitResult group = orchestrator.submit_next_level_group(
        C(11), {single_tensor_args(0xC000, TensorArgType::OUTPUT), single_tensor_args(0xD000, TensorArgType::OUTPUT)},
        config, {0, 1}
    );
    SubmitResult single =
        orchestrator.submit_next_level(C(12), single_tensor_args(0xE000, TensorArgType::OUTPUT), config, 0);
    orchestrator.close_run_submission(second_run);

    ASSERT_TRUE(endpoint0->wait_submitted(1));
    EXPECT_EQ(endpoint0->submitted()[0].task_slot, first.task_slot);
    EXPECT_TRUE(endpoint1->submitted().empty());
    EXPECT_FALSE(manager.has_staged_run(second_run));

    endpoint0->emit(WorkerProgressKind::ACCEPTED, endpoint0->submitted()[0]);
    endpoint0->emit(WorkerProgressKind::COMPLETED, endpoint0->submitted()[0]);

    ASSERT_TRUE(endpoint0->wait_submitted(2));
    ASSERT_TRUE(endpoint1->wait_submitted(1));
    std::vector<WorkerDispatch> worker0_submissions = endpoint0->submitted();
    std::vector<WorkerDispatch> worker1_submissions = endpoint1->submitted();
    ASSERT_EQ(worker0_submissions.size(), 2u);
    ASSERT_EQ(worker1_submissions.size(), 1u);
    EXPECT_EQ(worker0_submissions[1].task_slot, group.task_slot);
    EXPECT_EQ(worker1_submissions[0].task_slot, group.task_slot);
    EXPECT_FALSE(worker0_submissions[1].prepare_only);
    EXPECT_FALSE(worker1_submissions[0].prepare_only);

    endpoint0->emit(WorkerProgressKind::ACCEPTED, worker0_submissions[1]);
    endpoint1->emit(WorkerProgressKind::ACCEPTED, worker1_submissions[0]);
    endpoint0->emit(WorkerProgressKind::COMPLETED, worker0_submissions[1]);
    endpoint1->emit(WorkerProgressKind::COMPLETED, worker1_submissions[0]);

    ASSERT_TRUE(endpoint0->wait_submitted(3));
    worker0_submissions = endpoint0->submitted();
    ASSERT_EQ(worker0_submissions.size(), 3u);
    EXPECT_EQ(worker0_submissions[2].task_slot, single.task_slot);
    EXPECT_FALSE(worker0_submissions[2].prepare_only);
    endpoint0->emit(WorkerProgressKind::ACCEPTED, worker0_submissions[2]);
    endpoint0->emit(WorkerProgressKind::COMPLETED, worker0_submissions[2]);

    EXPECT_TRUE(orchestrator.wait_run_for(first_run, 3.0));
    EXPECT_TRUE(orchestrator.wait_run_for(second_run, 3.0));
    if (orchestrator.run_done(first_run)) orchestrator.release_run(first_run);
    if (orchestrator.run_done(second_run)) orchestrator.release_run(second_run);
}

// The endpoint must report acceptance as its own progress event, ahead of the
// completion event, so a waiter on wait_run_accepted is released while the task
// is still running rather than only once it finishes.
TEST(WorkerManagerTest, ControlPrepareUsesStableNextLevelWorkerId) {
    Ring allocator;
    allocator.init(/*heap_bytes=*/0);
    WorkerManager manager;
    std::atomic<int> worker7_prepares{0};
    std::atomic<int> worker3_prepares{0};

    manager.add_next_level_endpoint(std::make_unique<FakeEndpoint>(7, &worker7_prepares));
    manager.add_next_level_endpoint(std::make_unique<FakeEndpoint>(3, &worker3_prepares));
    manager.start(&allocator, [](WorkerCompletion) {}, {});

    std::array<uint8_t, CALLABLE_HASH_DIGEST_SIZE> digest{};
    manager.control_prepare(3, digest.data());

    manager.stop();
    allocator.shutdown();
    EXPECT_EQ(worker7_prepares.load(std::memory_order_relaxed), 0);
    EXPECT_EQ(worker3_prepares.load(std::memory_order_relaxed), 1);
}

// The losing side of the dispatch claim, driven by the real cancellation path
// rather than a simulated state write. `before_claim_cb` is the only point that
// can observe the window: everything else is either before the queue pop or
// after the launch.
TEST_F(SchedulerFixture, ACancellationThatWinsTheClaimStopsTheDispatch) {
    std::atomic<int> hook_calls{0};
    before_claim_hook = [this, &hook_calls](TaskSlot) {
        if (hook_calls.fetch_add(1) != 0) return;
        orch.fail_run_submission(run_id, std::make_exception_ptr(std::runtime_error("cancelled mid-dispatch")));
    };

    auto task = orch.submit_next_level(C(60), single_tensor_args(0x6000, TensorArgType::OUTPUT), cfg, 0);

    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (hook_calls.load() == 0 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_GT(hook_calls.load(), 0) << "the Scheduler never reached a dispatch claim";

    // Give the Scheduler its whole loop iteration; a lost claim must leave the
    // slot alone rather than continue into the launch.
    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    EXPECT_NE(S(task.task_slot).state.load(std::memory_order_acquire), TaskState::RUNNING)
        << "the dispatch overwrote a slot the cancellation already owned";
    {
        std::lock_guard<std::mutex> lk(mock_worker.dispatched_mu);
        EXPECT_TRUE(mock_worker.dispatched.empty()) << "a cancelled task was still handed to a worker";
    }
}

// `node.submit` is what a dispatch arrow is drawn back to, so the swimlane can
// only pair the two if these attributes carry the same run/slot the dispatch
// reports. A SUB submission is deliberately silent: it has no NEXT_LEVEL worker
// to hand off to.
TEST_F(SchedulerFixture, NextLevelSubmitEmitsAPairableHostSpan) {
    ScopedHostSpanCapture host_span_capture;

    auto submitted = orch.submit_next_level(C(0x42), single_tensor_args(0xCAFE, TensorArgType::OUTPUT), cfg, 0);

    ASSERT_TRUE(captured_host_span(simpler::host_trace::host_span_name(simpler::host_trace::HostSpan::Submit)));
    std::ostringstream expected;
    expected << "run_id=" << run_id << " task_slot=" << submitted.task_slot
             << " group_index=0 group_size=1 worker_id=0 role=facade";
    EXPECT_EQ(
        captured_host_span_attrs(simpler::host_trace::host_span_name(simpler::host_trace::HostSpan::Submit)),
        expected.str()
    );

    mock_worker.wait_running();
    mock_worker.complete();
    wait_consumed(submitted.task_slot);
}

// A dispatch pass the scheduler thread has completed since `before`, so a test
// can assert on what an iteration did without a wall-clock budget deciding the
// verdict: a loaded box waits longer here rather than failing.
void wait_dispatch_round_after(Scheduler &sched, uint64_t before) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (sched.dispatch_round_count() == before) {
        if (std::chrono::steady_clock::now() > deadline) {
            FAIL() << "Scheduler ran no dispatch pass after being notified";
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

TEST_F(SchedulerFixture, ADispatchingLoopIterationEmitsOneSpanCountingWhatItDid) {
    ScopedHostSpanCapture host_span_capture;

    auto submitted = orch.submit_next_level(C(0x42), single_tensor_args(0xCAFE, TensorArgType::OUTPUT), cfg, 0);
    mock_worker.wait_running();
    mock_worker.complete();
    wait_consumed(submitted.task_slot);

    const std::string loop_span = simpler::host_trace::host_span_name(simpler::host_trace::HostSpan::SchedulerLoop);
    ASSERT_TRUE(captured_host_span(loop_span));
    // The first one is the iteration that dispatched this task: nothing had
    // completed yet, so it drained none, and `spins` counts the iterations
    // before it that did neither.
    const std::string attrs = captured_host_span_attrs(loop_span);
    EXPECT_EQ(attrs.rfind("role=scheduler drained=0 dispatched=1 drain_ns=", 0), 0u) << attrs;
    EXPECT_NE(attrs.find(" spins="), std::string::npos) << attrs;
    EXPECT_EQ(sched.dispatched_total(), 1u);
}

TEST_F(SchedulerFixture, AnIterationThatNeitherDrainedNorDispatchedEmitsNothing) {
    // A wake with nothing ready is an ordinary event — the loop also skips its
    // wait entirely while any worker is busy — so an unbounded number of these
    // iterations can run per unit of work. The round counter is the positive
    // control: without it, a loop that never woke would pass this test.
    ScopedHostSpanCapture host_span_capture;

    const uint64_t rounds_before = sched.dispatch_round_count();
    sched.notify_ready();
    wait_dispatch_round_after(sched, rounds_before);

    EXPECT_TRUE(captured_host_spans_empty());
    EXPECT_EQ(sched.dispatched_total(), 0u);
}

TEST_F(SchedulerFixture, IndependentTaskDispatchedAndConsumed) {
    auto args_a = single_tensor_args(0xCAFE, TensorArgType::OUTPUT);
    auto res = orch.submit_next_level(C(42), args_a, cfg, 0);
    TaskSlot slot = res.task_slot;

    mock_worker.wait_running();
    ASSERT_GE(mock_worker.dispatched_count(), 1);
    EXPECT_EQ(mock_worker.dispatched[0].tensor_key, 0xCAFEu);
    EXPECT_EQ(mock_worker.dispatched[0].callable_hash0, 42u);

    mock_worker.complete();
    wait_consumed(slot);
}

TEST_F(SchedulerFixture, DependentTaskDispatchedAfterProducerCompletes) {
    auto args_a = single_tensor_args(0xBEEF, TensorArgType::OUTPUT);
    auto a = orch.submit_next_level(C(10), args_a, cfg, 0);

    auto args_b = single_tensor_args(0xBEEF, TensorArgType::INPUT);
    auto b = orch.submit_next_level(C(11), args_b, cfg, 0);
    EXPECT_EQ(S(b.task_slot).state.load(), TaskState::PENDING);

    mock_worker.wait_running();
    EXPECT_EQ(mock_worker.dispatched[0].callable_hash0, 10u);
    mock_worker.complete();  // A done

    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
    while (mock_worker.dispatched_count() < 2 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_GE(mock_worker.dispatched_count(), 2);
    EXPECT_EQ(mock_worker.dispatched[1].callable_hash0, 11u);

    mock_worker.complete();  // B done
    wait_consumed(b.task_slot);
    (void)a;
}

TEST_F(SchedulerFixture, ExplicitTaskDependencyOrdersIndependentTaskWithoutRetainingProducer) {
    auto producer = orch.submit_next_level(C(12), single_tensor_args(0xA100, TensorArgType::OUTPUT), cfg, 0);
    EXPECT_EQ(producer.run_id, run_id);

    TaskArgs consumer_args = single_tensor_args(0xB200, TensorArgType::OUTPUT);
    consumer_args.add_dep_wait(producer);
    auto consumer = orch.submit_next_level(C(13), consumer_args, cfg, 0);

    EXPECT_EQ(S(consumer.task_slot).state.load(std::memory_order_acquire), TaskState::PENDING);
    EXPECT_EQ(S(consumer.task_slot).fanin_count.load(std::memory_order_acquire), 1);
    EXPECT_TRUE(S(consumer.task_slot).fanin_producers.empty());
    {
        std::lock_guard<std::mutex> lk(S(producer.task_slot).fanout_mu);
        EXPECT_EQ(S(producer.task_slot).fanout_consumers, (std::vector<TaskSlot>{consumer.task_slot}));
        EXPECT_EQ(S(producer.task_slot).fanout_total, 0);
    }

    mock_worker.wait_running();
    ASSERT_EQ(mock_worker.dispatched_count(), 1);
    EXPECT_EQ(mock_worker.dispatched[0].callable_hash0, 12u);
    mock_worker.complete();

    wait_consumed(producer.task_slot);
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
    while (mock_worker.dispatched_count() < 2 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(mock_worker.dispatched_count(), 2);
    EXPECT_EQ(mock_worker.dispatched[1].callable_hash0, 13u);

    mock_worker.complete();
    wait_consumed(consumer.task_slot);
}

TEST_F(SchedulerFixture, ExplicitWaitAndRetainDependenciesDeduplicateAndKeepProducerAlive) {
    auto producer = orch.submit_next_level(C(22), single_tensor_args(0xFA00, TensorArgType::OUTPUT), cfg, 0);

    TaskArgs consumer_args = single_tensor_args(0xFB00, TensorArgType::OUTPUT);
    consumer_args.add_dep_wait(producer);
    consumer_args.add_dep(producer);
    auto consumer = orch.submit_next_level(C(23), consumer_args, cfg, 0);

    EXPECT_EQ(S(consumer.task_slot).state.load(std::memory_order_acquire), TaskState::PENDING);
    EXPECT_EQ(S(consumer.task_slot).fanin_count.load(std::memory_order_acquire), 1);
    EXPECT_EQ(S(consumer.task_slot).fanin_producers, (std::vector<TaskSlot>{producer.task_slot}));
    {
        std::lock_guard<std::mutex> lk(S(producer.task_slot).fanout_mu);
        EXPECT_EQ(S(producer.task_slot).fanout_consumers, (std::vector<TaskSlot>{consumer.task_slot}));
        EXPECT_EQ(S(producer.task_slot).fanout_total, 1);
    }

    mock_worker.wait_running();
    mock_worker.complete();

    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
    while (mock_worker.dispatched_count() < 2 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(mock_worker.dispatched_count(), 2);
    EXPECT_EQ(mock_worker.dispatched[1].callable_hash0, 23u);
    EXPECT_EQ(S(producer.task_slot).state.load(std::memory_order_acquire), TaskState::COMPLETED);

    mock_worker.complete();
    wait_consumed(producer.task_slot);
    wait_consumed(consumer.task_slot);
}

TEST_F(SchedulerFixture, ExplicitTaskDependencyOnAnAlreadyConsumedProducerIsSatisfied) {
    auto producer = orch.submit_next_level(C(18), single_tensor_args(0xF600, TensorArgType::OUTPUT), cfg, 0);
    mock_worker.wait_running();
    mock_worker.complete();
    wait_consumed(producer.task_slot);

    TaskArgs consumer_args = single_tensor_args(0xF700, TensorArgType::OUTPUT);
    consumer_args.add_dep_wait(producer);
    auto consumer = orch.submit_next_level(C(19), consumer_args, cfg, 0);

    EXPECT_EQ(S(consumer.task_slot).fanin_count.load(std::memory_order_acquire), 0);
    EXPECT_NE(S(consumer.task_slot).state.load(std::memory_order_acquire), TaskState::PENDING);
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
    while (mock_worker.dispatched_count() < 2 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(mock_worker.dispatched_count(), 2);
    EXPECT_EQ(mock_worker.dispatched[1].callable_hash0, 19u);

    mock_worker.complete();
    wait_consumed(consumer.task_slot);
}

TEST_F(SchedulerFixture, FailedExplicitTaskDependencyPoisonsConsumer) {
    auto producer = orch.submit_next_level(C(20), single_tensor_args(0xF800, TensorArgType::OUTPUT), cfg, 0);
    TaskArgs consumer_args = single_tensor_args(0xF900, TensorArgType::OUTPUT);
    consumer_args.add_dep_wait(producer);
    auto consumer = orch.submit_next_level(C(21), consumer_args, cfg, 0);

    EXPECT_EQ(S(consumer.task_slot).state.load(std::memory_order_acquire), TaskState::PENDING);
    mock_worker.wait_running();
    mock_worker.complete_with_error("explicit producer boom");

    wait_consumed(producer.task_slot);
    wait_consumed(consumer.task_slot);
    EXPECT_TRUE(orch.run_failed(run_id));
    EXPECT_EQ(mock_worker.dispatched_count(), 1);
}

TEST_F(SchedulerFixture, ExplicitTaskDependencyDeduplicatesAnInferredLifetimeEdge) {
    auto producer = orch.submit_next_level(C(14), single_tensor_args(0xC300, TensorArgType::OUTPUT), cfg, 0);

    TaskArgs consumer_args = single_tensor_args(0xC300, TensorArgType::INPUT);
    consumer_args.add_dep_wait(producer);
    consumer_args.add_dep_wait(producer);
    auto consumer = orch.submit_next_level(C(15), consumer_args, cfg, 0);

    EXPECT_EQ(S(consumer.task_slot).fanin_count.load(std::memory_order_acquire), 1);
    EXPECT_EQ(S(consumer.task_slot).fanin_producers, (std::vector<TaskSlot>{producer.task_slot}));
    {
        std::lock_guard<std::mutex> lk(S(producer.task_slot).fanout_mu);
        EXPECT_EQ(S(producer.task_slot).fanout_consumers, (std::vector<TaskSlot>{consumer.task_slot}));
        EXPECT_EQ(S(producer.task_slot).fanout_total, 1);
    }

    mock_worker.wait_running();
    mock_worker.complete();
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
    while (mock_worker.dispatched_count() < 2 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(mock_worker.dispatched_count(), 2);
    mock_worker.complete();
    wait_consumed(producer.task_slot);
    wait_consumed(consumer.task_slot);
}

TEST_F(SchedulerFixture, ExplicitTaskDependencyRejectsAHandleFromAnotherRunBeforeAllocating) {
    auto producer = orch.submit_next_level(C(16), single_tensor_args(0xD400, TensorArgType::OUTPUT), cfg, 0);
    TaskHandle foreign = producer;
    foreign.run_id++;

    TaskArgs consumer_args = single_tensor_args(0xE500, TensorArgType::OUTPUT);
    consumer_args.add_dep_wait(foreign);
    int32_t next_task_id = allocator.next_task_id();
    EXPECT_THROW((void)orch.submit_next_level(C(17), consumer_args, cfg, 0), std::invalid_argument);
    EXPECT_EQ(allocator.next_task_id(), next_task_id);

    mock_worker.wait_running();
    mock_worker.complete();
    wait_consumed(producer.task_slot);
}

// Issue #1024: composed child kernels can carry far more tensor args than a
// top-level entry (repro: 76 tensors + 2 scalars = 3064-byte blob). The
// mailbox must hold any blob the runtime itself accepts, i.e. up to
// CHIP_MAX_TENSOR_ARGS / CHIP_MAX_SCALAR_ARGS.
TEST_F(SchedulerFixture, ComposedKernelArgsFitTheTaskFrame) {
    constexpr size_t max_blob = TASK_ARGS_BLOB_HEADER_SIZE +
                                static_cast<size_t>(CHIP_MAX_TENSOR_ARGS) * sizeof(ChipTensor) +
                                static_cast<size_t>(CHIP_MAX_SCALAR_ARGS) * sizeof(uint64_t);
    EXPECT_GE(remote_l3::MAX_FRAME_PAYLOAD_BYTES, max_blob);

    TaskArgs args;
    for (int i = 0; i < 76; ++i) {
        Tensor t = wire_tensor(0x1000u + static_cast<uint64_t>(i) * 0x100u);
        args.add_tensor(t, TensorArgType::OUTPUT);
    }
    args.add_scalar(1);
    args.add_scalar(2);

    auto res = orch.submit_next_level(C(76), args, cfg, 0);

    mock_worker.wait_running();
    ASSERT_GE(mock_worker.dispatched_count(), 1)
        << "dispatch never reached the child: args blob exceeds mailbox capacity";
    EXPECT_EQ(mock_worker.dispatched[0].callable_hash0, 76u);

    mock_worker.complete();
    wait_consumed(res.task_slot);
}

TEST_F(SchedulerFixture, FailedProducerPoisonsDependentTask) {
    auto args_a = single_tensor_args(0xD00D, TensorArgType::OUTPUT);
    auto a = orch.submit_next_level(C(21), args_a, cfg, 0);

    auto args_b = single_tensor_args(0xD00D, TensorArgType::INPUT);
    auto b = orch.submit_next_level(C(22), args_b, cfg, 0);
    EXPECT_EQ(S(b.task_slot).state.load(), TaskState::PENDING);

    mock_worker.wait_running();
    ASSERT_EQ(mock_worker.dispatched_count(), 1);
    EXPECT_EQ(mock_worker.dispatched[0].callable_hash0, 21u);

    mock_worker.complete_with_error("root task boom");

    wait_consumed(a.task_slot);
    wait_consumed(b.task_slot);
    EXPECT_TRUE(orch.run_failed(run_id));
    EXPECT_EQ(mock_worker.dispatched_count(), 1) << "poisoned consumer must not dispatch";
    EXPECT_EQ(S(a.task_slot).state.load(), TaskState::CONSUMED);
    EXPECT_EQ(S(b.task_slot).state.load(), TaskState::CONSUMED);
}

// ===========================================================================
// Group task tests -- fixture with 3 ControlledWorkers
// ===========================================================================

struct GroupSchedulerFixture : public ::testing::Test {
    TensorMap tm;
    Ring allocator;
    Scope scope;
    ReadyQueue rq_sub;
    NextLevelReadyQueues rq_next_level;
    Orchestrator orch;
    ControlledWorker worker_a;
    ControlledWorker worker_b;
    ControlledWorker worker_c;
    ControlledWorker sub_worker_a;
    ControlledWorker sub_worker_b;
    WorkerManager manager;
    Scheduler sched;
    CallConfig cfg;
    RunId run_id{INVALID_RUN_ID};
    std::chrono::milliseconds reservation_stall_warn_after{std::chrono::seconds(5)};
    Scheduler::ReservationStallSink reservation_stall_sink{nullptr};
    void *reservation_stall_sink_context{nullptr};
    std::function<void()> after_group_phase_hook;

    std::vector<TaskSlot> consumed_slots;
    std::mutex consumed_mu;

    TaskSlotState &S(TaskSlot id) { return *allocator.slot_state(id); }

    void SetUp() override {
        allocator.init(/*heap_bytes=*/1ULL << 20);

        manager.add_next_level_endpoint(worker_a.endpoint(0));
        manager.add_next_level_endpoint(worker_b.endpoint(1));
        manager.add_next_level_endpoint(worker_c.endpoint(2));
        manager.add_sub_endpoint(sub_worker_a.endpoint(0, true));
        manager.add_sub_endpoint(sub_worker_b.endpoint(1, true));
        manager.start(
            &allocator,
            [this](WorkerCompletion completion) {
                sched.worker_done(std::move(completion));
            },
            [this](WorkerDispatch dispatch) {
                orch.mark_task_accepted(dispatch.task_slot);
            }
        );
        rq_next_level.reset(manager.next_level_worker_ids());
        orch.init(&tm, &allocator, &scope, &rq_sub, &rq_next_level, &manager, [this] {
            sched.notify_ready();
        });
        run_id = orch.begin_run();

        Scheduler::Config c;
        c.ring = &allocator;
        c.ready_sub_queue = &rq_sub;
        c.ready_next_level_queues = &rq_next_level;
        c.manager = &manager;
        c.enqueue_ready_cb = [this](TaskSlot slot) {
            orch.enqueue_ready(slot);
        };
        // Same gate Worker::start installs. Without it the scheduler takes the
        // unpartitioned branch, which is not the one #1565's group reservation
        // and placement run through.
        c.active_run_cb = [this] {
            return orch.dispatchable_run_id();
        };
        c.on_consumed_cb = [this](TaskSlot s) {
            orch.on_consumed(s);
            std::lock_guard<std::mutex> lk(consumed_mu);
            consumed_slots.push_back(s);
        };
        c.on_task_failed_cb = [this](TaskSlot s, const std::string &message) {
            orch.report_task_error(s, message);
        };
        c.reservation_stall_warn_after = reservation_stall_warn_after;
        c.reservation_stall_sink = reservation_stall_sink;
        c.reservation_stall_sink_context = reservation_stall_sink_context;
        c.after_group_phase_cb = [this] {
            if (after_group_phase_hook) after_group_phase_hook();
        };
        sched.start(c);
    }

    void TearDown() override {
        worker_a.drain();
        worker_b.drain();
        worker_c.drain();
        sub_worker_a.drain();
        sub_worker_b.drain();
        sched.stop();
        manager.stop();
        allocator.shutdown();
    }

    void wait_consumed(TaskSlot slot, int timeout_ms = 1000) {
        auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (std::chrono::steady_clock::now() < deadline) {
            {
                std::lock_guard<std::mutex> lk(consumed_mu);
                for (TaskSlot s : consumed_slots)
                    if (s == slot) return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        FAIL() << "Timed out waiting for slot " << slot << " to be consumed";
    }
};

struct ReservationStallCapture {
    std::atomic<int> report_count{0};
    TaskSlot group_slot{INVALID_SLOT};
    std::array<int32_t, 3> busy_target_worker_ids{};
    size_t busy_target_count{0};
    std::array<int32_t, 3> idle_queued_target_worker_ids{};
    std::array<TaskSlot, 3> idle_queued_single_head_slots{};
    size_t idle_queued_target_count{0};
};

void capture_reservation_stall(void *context, const Scheduler::ReservationStallDiagnostic &diagnostic) noexcept {
    auto *capture = static_cast<ReservationStallCapture *>(context);
    capture->group_slot = diagnostic.group_slot;
    capture->busy_target_count = std::min(diagnostic.busy_target_count, capture->busy_target_worker_ids.size());
    if (capture->busy_target_count > 0) {
        std::copy_n(
            diagnostic.busy_target_worker_ids, capture->busy_target_count, capture->busy_target_worker_ids.begin()
        );
    }
    capture->idle_queued_target_count =
        std::min(diagnostic.idle_queued_target_count, capture->idle_queued_target_worker_ids.size());
    if (capture->idle_queued_target_count > 0) {
        std::copy_n(
            diagnostic.idle_queued_target_worker_ids, capture->idle_queued_target_count,
            capture->idle_queued_target_worker_ids.begin()
        );
        std::copy_n(
            diagnostic.idle_queued_single_head_slots, capture->idle_queued_target_count,
            capture->idle_queued_single_head_slots.begin()
        );
    }
    capture->report_count.fetch_add(1, std::memory_order_release);
}

struct ReservationStallSchedulerFixture : public GroupSchedulerFixture {
    ReservationStallCapture stall_capture;

    ReservationStallSchedulerFixture() {
        reservation_stall_warn_after = std::chrono::milliseconds(20);
        reservation_stall_sink = capture_reservation_stall;
        reservation_stall_sink_context = &stall_capture;
    }
};

TEST_F(ReservationStallSchedulerFixture, ReportsStructuralStallOncePerEpisode) {
    auto running_a = orch.submit_next_level(C(88), single_tensor_args(0x110, TensorArgType::OUTPUT), cfg, 0);
    auto running_b = orch.submit_next_level(C(89), single_tensor_args(0x111, TensorArgType::OUTPUT), cfg, 1);
    worker_a.wait_running();
    worker_b.wait_running();
    EXPECT_TRUE(worker_a.is_running.load(std::memory_order_acquire));
    EXPECT_TRUE(worker_b.is_running.load(std::memory_order_acquire));

    auto group = orch.submit_next_level_group(
        C(90), {single_tensor_args(0x112, TensorArgType::OUTPUT), single_tensor_args(0x113, TensorArgType::OUTPUT)},
        cfg, {0, 1}
    );
    auto single_a = orch.submit_next_level(C(91), single_tensor_args(0x114, TensorArgType::OUTPUT), cfg, 0);
    auto single_b = orch.submit_next_level(C(92), single_tensor_args(0x115, TensorArgType::OUTPUT), cfg, 1);

    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    EXPECT_EQ(stall_capture.report_count.load(std::memory_order_acquire), 0);

    worker_a.complete();
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
    while (stall_capture.report_count.load(std::memory_order_acquire) == 0 &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ(stall_capture.report_count.load(std::memory_order_acquire), 1);
    EXPECT_EQ(stall_capture.group_slot, group.task_slot);
    EXPECT_EQ(stall_capture.busy_target_count, 1u);
    EXPECT_EQ(stall_capture.busy_target_worker_ids[0], 1);
    EXPECT_EQ(stall_capture.idle_queued_target_count, 1u);
    EXPECT_EQ(stall_capture.idle_queued_target_worker_ids[0], 0);
    EXPECT_EQ(stall_capture.idle_queued_single_head_slots[0], single_a.task_slot);
    EXPECT_EQ(worker_a.dispatched_count(), 1);

    for (int i = 0; i < 3; ++i)
        sched.notify_ready();
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    EXPECT_EQ(stall_capture.report_count.load(std::memory_order_acquire), 1);

    worker_b.complete();
    deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while ((worker_a.dispatched_count() < 2 || worker_b.dispatched_count() < 2) &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ(worker_a.dispatched_count(), 2);
    EXPECT_EQ(worker_b.dispatched_count(), 2);
    worker_a.complete();
    worker_b.complete();

    deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while ((worker_a.dispatched_count() < 3 || worker_b.dispatched_count() < 3) &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ(worker_a.dispatched_count(), 3);
    EXPECT_EQ(worker_b.dispatched_count(), 3);
    worker_a.complete();
    worker_b.complete();

    wait_consumed(running_a.task_slot);
    wait_consumed(running_b.task_slot);
    wait_consumed(group.task_slot);
    wait_consumed(single_a.task_slot);
    wait_consumed(single_b.task_slot);
}

TEST_F(GroupSchedulerFixture, GroupDispatchesToNWorkers) {
    TaskArgs a0 = single_tensor_args(0xA0, TensorArgType::OUTPUT);
    TaskArgs a1 = single_tensor_args(0xA1, TensorArgType::OUTPUT);

    auto res = orch.submit_next_level_group(C(42), {a0, a1}, cfg, {0, 1});
    TaskSlot slot = res.task_slot;

    worker_a.wait_running();
    worker_b.wait_running();

    EXPECT_EQ(worker_a.dispatched_count(), 1);
    EXPECT_EQ(worker_b.dispatched_count(), 1);

    EXPECT_EQ(worker_a.dispatched[0].tensor_key, 0xA0u);
    EXPECT_EQ(worker_b.dispatched[0].tensor_key, 0xA1u);
    (void)slot;

    worker_a.complete();
    worker_b.complete();
    wait_consumed(slot);
}

TEST_F(GroupSchedulerFixture, SubGroupUsesTheAllocationFreeGroupCommitPath) {
    TaskArgs a0 = single_tensor_args(0xA2, TensorArgType::OUTPUT);
    TaskArgs a1 = single_tensor_args(0xA3, TensorArgType::OUTPUT);
    auto res = orch.submit_sub_group(C(44), {a0, a1});

    sub_worker_a.wait_running();
    sub_worker_b.wait_running();
    EXPECT_EQ(sub_worker_a.dispatched_count(), 1);
    EXPECT_EQ(sub_worker_b.dispatched_count(), 1);
    EXPECT_EQ(S(res.task_slot).state.load(std::memory_order_acquire), TaskState::RUNNING);

    sub_worker_a.complete();
    sub_worker_b.complete();
    wait_consumed(res.task_slot);
}

TEST_F(GroupSchedulerFixture, GroupMapsEachMemberToItsTargetWorkerIdNotIndex) {
    // Reversed target order: member 0 -> worker id 1 (worker_b), member 1 ->
    // worker id 0 (worker_a). A map-by-registration-index bug would instead
    // send member 0 (a0) to worker_a; the reversed keys catch it.
    TaskArgs a0 = single_tensor_args(0xA0, TensorArgType::OUTPUT);
    TaskArgs a1 = single_tensor_args(0xA1, TensorArgType::OUTPUT);

    auto res = orch.submit_next_level_group(C(42), {a0, a1}, cfg, {1, 0});
    TaskSlot slot = res.task_slot;

    worker_a.wait_running();
    worker_b.wait_running();

    EXPECT_EQ(worker_a.dispatched_count(), 1);
    EXPECT_EQ(worker_b.dispatched_count(), 1);

    EXPECT_EQ(worker_b.dispatched[0].tensor_key, 0xA0u);
    EXPECT_EQ(worker_a.dispatched[0].tensor_key, 0xA1u);
    (void)slot;

    worker_a.complete();
    worker_b.complete();
    wait_consumed(slot);
}

TEST_F(GroupSchedulerFixture, GroupCompletesOnlyWhenAllDone) {
    TaskArgs a0 = single_tensor_args(0xB0, TensorArgType::OUTPUT);
    TaskArgs a1 = single_tensor_args(0xB1, TensorArgType::OUTPUT);
    auto res = orch.submit_next_level_group(C(42), {a0, a1}, cfg, {0, 1});
    TaskSlot slot = res.task_slot;

    worker_a.wait_running();
    worker_b.wait_running();

    worker_a.complete();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_EQ(S(slot).state.load(), TaskState::RUNNING);

    worker_b.complete();
    wait_consumed(slot);
}

TEST_F(GroupSchedulerFixture, BlockedGroupReservesTargetsThatBecomeIdleOneAtATime) {
    auto running_a = orch.submit_next_level(C(70), single_tensor_args(0xF0, TensorArgType::OUTPUT), cfg, 0);
    auto running_b = orch.submit_next_level(C(71), single_tensor_args(0xF1, TensorArgType::OUTPUT), cfg, 1);
    worker_a.wait_running();
    worker_b.wait_running();
    ASSERT_TRUE(worker_a.is_running.load());
    ASSERT_TRUE(worker_b.is_running.load());

    TaskArgs group_a = single_tensor_args(0xF2, TensorArgType::OUTPUT);
    TaskArgs group_b = single_tensor_args(0xF3, TensorArgType::OUTPUT);
    auto group = orch.submit_next_level_group(C(72), {group_a, group_b}, cfg, {1, 0});
    auto single_a = orch.submit_next_level(C(73), single_tensor_args(0xF4, TensorArgType::OUTPUT), cfg, 0);
    auto single_b = orch.submit_next_level(C(74), single_tensor_args(0xF5, TensorArgType::OUTPUT), cfg, 1);
    auto unrelated = orch.submit_next_level(C(75), single_tensor_args(0xF6, TensorArgType::OUTPUT), cfg, 2);

    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (worker_c.dispatched_count() == 0 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(worker_c.dispatched_count(), 1);
    EXPECT_EQ(worker_c.dispatched[0].callable_hash0, 75u);
    worker_c.complete();

    worker_a.complete();
    deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
    while (worker_a.dispatched_count() == 1 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ(worker_a.dispatched_count(), 1) << "blocked group must neither dispatch partially nor yield to singles";
    EXPECT_EQ(S(group.task_slot).state.load(), TaskState::READY);

    worker_b.complete();
    deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while ((worker_a.dispatched_count() < 2 || worker_b.dispatched_count() < 2) &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_GE(worker_a.dispatched_count(), 2);
    ASSERT_GE(worker_b.dispatched_count(), 2);
    EXPECT_EQ(worker_a.dispatched[1].callable_hash0, 72u);
    EXPECT_EQ(worker_b.dispatched[1].callable_hash0, 72u);

    // Completing one group member makes only worker A idle. Its queued single
    // must progress from the incomplete-member wake while worker B still runs
    // the other member and the group remains aggregate-incomplete.
    worker_a.complete();
    deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (worker_a.dispatched_count() < 3 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_GE(worker_a.dispatched_count(), 3);
    EXPECT_EQ(worker_b.dispatched_count(), 2);
    EXPECT_EQ(S(group.task_slot).state.load(), TaskState::RUNNING);
    EXPECT_EQ(worker_a.dispatched[2].callable_hash0, 73u);
    worker_a.complete();

    worker_b.complete();
    deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (worker_b.dispatched_count() < 3 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_GE(worker_b.dispatched_count(), 3);
    EXPECT_EQ(worker_b.dispatched[2].callable_hash0, 74u);
    worker_b.complete();

    wait_consumed(running_a.task_slot);
    wait_consumed(running_b.task_slot);
    wait_consumed(group.task_slot);
    wait_consumed(single_a.task_slot);
    wait_consumed(single_b.task_slot);
    wait_consumed(unrelated.task_slot);
}

TEST(SchedulerDispatchPassTest, ActiveRunSwitchCannotBypassSuccessorGroupReservation) {
    constexpr RunId run_a = 41;
    constexpr RunId run_b = 42;

    Ring allocator;
    ReadyQueue rq_sub;
    NextLevelReadyQueues rq_next_level;
    ControlledWorker worker_a;
    ControlledWorker worker_b;
    WorkerManager manager;
    Scheduler sched;

    allocator.init(/*heap_bytes=*/0);

    manager.add_next_level_endpoint(worker_a.endpoint(0));
    manager.add_next_level_endpoint(worker_b.endpoint(1));
    manager.start(
        &allocator,
        [&sched](WorkerCompletion completion) {
            sched.worker_done(std::move(completion));
        },
        [](WorkerDispatch) {}
    );
    rq_next_level.reset(manager.next_level_worker_ids());

    auto allocate_slot = [&](RunId run_id, uint8_t callable_seed, int32_t worker_id, bool group) {
        AllocResult allocation = allocator.alloc(/*heap_bytes=*/0, /*scope_depth=*/0);
        TaskSlotState &state = *allocator.slot_state(allocation.slot);
        state.reset();
        state.run_id = run_id;
        state.pipeline_lease = PipelineSlotLease{/*slot_id=*/0, /*reserved=*/0, /*generation=*/run_id};
        state.worker_type = WorkerType::NEXT_LEVEL;
        state.callable = C(callable_seed);
        state.target_worker_ids.push_back(worker_id);
        if (group) {
            state.is_group_ = true;
            state.task_args_list.push_back(single_tensor_args(callable_seed, TensorArgType::OUTPUT));
            rq_next_level.push_group(run_id, allocation.slot);
        } else {
            state.task_args = single_tensor_args(callable_seed, TensorArgType::OUTPUT);
            rq_next_level.push_single(worker_id, run_id, allocation.slot);
        }
        state.state.store(TaskState::READY, std::memory_order_release);
        return allocation.slot;
    };

    // Run A's group occupies worker 1. Run B's group and following single
    // both target worker 0, so the group head owns that worker reservation.
    allocate_slot(run_a, /*callable_seed=*/70, /*worker_id=*/1, /*group=*/true);
    allocate_slot(run_b, /*callable_seed=*/71, /*worker_id=*/0, /*group=*/true);
    allocate_slot(run_b, /*callable_seed=*/72, /*worker_id=*/0, /*group=*/false);

    std::atomic<RunId> active_run{run_a};
    Scheduler::Config config;
    config.ring = &allocator;
    config.ready_sub_queue = &rq_sub;
    config.ready_next_level_queues = &rq_next_level;
    config.manager = &manager;
    config.enqueue_ready_cb = [&](TaskSlot slot) {
        TaskSlotState &state = *allocator.slot_state(slot);
        if (state.is_group()) {
            rq_next_level.push_group(state.run_id, slot);
        } else {
            rq_next_level.push_single(state.target_worker_id(0), state.run_id, slot);
        }
    };
    config.active_run_cb = [&] {
        return active_run.load(std::memory_order_acquire);
    };
    // The run switch lands after the group phase selected A and before the
    // singles phase can select a queue partition. Production run admission
    // advances the scheduler wake generation (ready_notify_cb_), so the seam
    // must signal the switch the same way: in the edge-triggered wake model
    // the switch itself is the wake event.
    config.before_claim_cb = [&](TaskSlot slot) {
        if (allocator.slot_state(slot)->run_id == run_a) {
            active_run.store(run_b, std::memory_order_release);
            sched.notify_ready();
        }
    };
    config.on_consumed_cb = [&](TaskSlot slot) {
        allocator.slot_state(slot)->state.store(TaskState::CONSUMED, std::memory_order_release);
        allocator.release(slot);
    };
    config.on_task_failed_cb = [](TaskSlot, const std::string &) {};
    sched.start(config);

    worker_a.wait_running();
    worker_b.wait_running();
    EXPECT_EQ(worker_a.dispatched_count(), 1);
    EXPECT_EQ(worker_b.dispatched_count(), 1);
    if (worker_a.dispatched_count() == 1) {
        std::lock_guard<std::mutex> lock(worker_a.dispatched_mu);
        EXPECT_EQ(worker_a.dispatched[0].callable_hash0, 71u)
            << "run B's group must dispatch before its single on the same target";
    }
    if (worker_b.dispatched_count() == 1) {
        std::lock_guard<std::mutex> lock(worker_b.dispatched_mu);
        EXPECT_EQ(worker_b.dispatched[0].callable_hash0, 70u);
    }

    if (worker_a.is_running.load(std::memory_order_acquire)) worker_a.complete();
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (worker_a.dispatched_count() < 2 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ(worker_a.dispatched_count(), 2);
    worker_a.wait_running();
    if (worker_a.dispatched_count() == 2) {
        std::lock_guard<std::mutex> lock(worker_a.dispatched_mu);
        EXPECT_EQ(worker_a.dispatched[1].callable_hash0, 72u);
    }

    if (worker_a.is_running.load(std::memory_order_acquire)) worker_a.complete();
    if (worker_b.is_running.load(std::memory_order_acquire)) worker_b.complete();
    sched.stop();
    manager.stop();
    allocator.shutdown();
}

TEST_F(GroupSchedulerFixture, ConsecutiveGroupsReserveOnlyBlockedHeadTargets) {
    SubmitResult first_group;
    SubmitResult second_group;
    SubmitResult single_a;
    SubmitResult single_c;
    {
        std::lock_guard<std::mutex> scheduler_pause(sched.loop_mutex());
        first_group = orch.submit_next_level_group(
            C(80), {single_tensor_args(0x100, TensorArgType::OUTPUT), single_tensor_args(0x101, TensorArgType::OUTPUT)},
            cfg, {0, 1}
        );
        second_group = orch.submit_next_level_group(
            C(81), {single_tensor_args(0x102, TensorArgType::OUTPUT), single_tensor_args(0x103, TensorArgType::OUTPUT)},
            cfg, {1, 2}
        );
        single_a = orch.submit_next_level(C(82), single_tensor_args(0x104, TensorArgType::OUTPUT), cfg, 0);
        single_c = orch.submit_next_level(C(83), single_tensor_args(0x105, TensorArgType::OUTPUT), cfg, 2);
    }

    worker_a.wait_running();
    worker_b.wait_running();
    ASSERT_EQ(worker_a.dispatched_count(), 1);
    ASSERT_EQ(worker_b.dispatched_count(), 1);
    EXPECT_EQ(worker_a.dispatched[0].callable_hash0, 80u);
    EXPECT_EQ(worker_b.dispatched[0].callable_hash0, 80u);
    EXPECT_EQ(worker_c.dispatched_count(), 0);

    worker_a.complete();
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (worker_a.dispatched_count() < 2 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(worker_a.dispatched_count(), 2);
    EXPECT_EQ(worker_a.dispatched[1].callable_hash0, 82u);
    EXPECT_EQ(worker_c.dispatched_count(), 0);
    EXPECT_EQ(S(second_group.task_slot).state.load(), TaskState::READY);

    worker_a.complete();
    worker_b.complete();
    deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while ((worker_b.dispatched_count() < 2 || worker_c.dispatched_count() < 1) &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(worker_b.dispatched_count(), 2);
    ASSERT_EQ(worker_c.dispatched_count(), 1);
    EXPECT_EQ(worker_b.dispatched[1].callable_hash0, 81u);
    EXPECT_EQ(worker_c.dispatched[0].callable_hash0, 81u);

    worker_b.complete();
    worker_c.complete();
    deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (worker_c.dispatched_count() < 2 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(worker_c.dispatched_count(), 2);
    EXPECT_EQ(worker_c.dispatched[1].callable_hash0, 83u);
    worker_c.complete();

    wait_consumed(first_group.task_slot);
    wait_consumed(second_group.task_slot);
    wait_consumed(single_a.task_slot);
    wait_consumed(single_c.task_slot);
}

TEST_F(GroupSchedulerFixture, TearDownDrainsCurrentAndQueuedDispatches) {
    // The verification is the teardown itself: work is left deliberately in
    // both states — running and queued-but-undispatched — across NEXT_LEVEL
    // and SUB workers, so every registered worker type must drain cleanly.
    {
        std::lock_guard<std::mutex> scheduler_pause(sched.loop_mutex());
        (void)orch.submit_next_level_group(
            C(84), {single_tensor_args(0x106, TensorArgType::OUTPUT), single_tensor_args(0x107, TensorArgType::OUTPUT)},
            cfg, {0, 1}
        );
        (void)orch.submit_next_level_group(
            C(85), {single_tensor_args(0x108, TensorArgType::OUTPUT), single_tensor_args(0x109, TensorArgType::OUTPUT)},
            cfg, {1, 2}
        );
        (void)orch.submit_next_level(C(86), single_tensor_args(0x10A, TensorArgType::OUTPUT), cfg, 0);
        (void)orch.submit_next_level(C(87), single_tensor_args(0x10B, TensorArgType::OUTPUT), cfg, 2);
        (void)orch.submit_sub_group(
            C(88), {single_tensor_args(0x10C, TensorArgType::OUTPUT), single_tensor_args(0x10D, TensorArgType::OUTPUT)}
        );
    }

    worker_a.wait_running();
    worker_b.wait_running();
    sub_worker_a.wait_running();
    sub_worker_b.wait_running();
    EXPECT_TRUE(worker_a.is_running.load(std::memory_order_acquire));
    EXPECT_TRUE(worker_b.is_running.load(std::memory_order_acquire));
    EXPECT_TRUE(sub_worker_a.is_running.load(std::memory_order_acquire));
    EXPECT_TRUE(sub_worker_b.is_running.load(std::memory_order_acquire));
}

TEST_F(GroupSchedulerFixture, QueuedSingleRunsAfterItsWorkerFreesUp) {
    auto first = orch.submit_next_level(C(81), single_tensor_args(0x1A, TensorArgType::OUTPUT), cfg, 0);
    worker_a.wait_running();
    EXPECT_EQ(worker_a.dispatched_count(), 1);

    auto queued = orch.submit_next_level(C(82), single_tensor_args(0x1B, TensorArgType::OUTPUT), cfg, 0);
    EXPECT_EQ(worker_a.dispatched_count(), 1);

    worker_a.complete();
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (worker_a.dispatched_count() < 2 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(worker_a.dispatched_count(), 2) << "the queued single never reached the worker that freed up";
    EXPECT_EQ(worker_a.dispatched[1].callable_hash0, 82u);
    worker_a.complete();

    wait_consumed(first.task_slot);
    wait_consumed(queued.task_slot);
}

TEST_F(GroupSchedulerFixture, GroupPublishedBetweenGroupAndSinglePhasesStillOwnsItsTargets) {
    SubmitResult second_group;
    SubmitResult single_a;
    SubmitResult single_c;
    std::atomic<bool> published{false};
    std::promise<void> publication_done;
    std::future<void> publication_future = publication_done.get_future();
    after_group_phase_hook = [&] {
        // The scheduler runs a group phase every dispatch pass, including an
        // empty one it may reach before this thread's first_group submission is
        // visible. Publishing then would place second_group while cores 0/1 are
        // still idle, so it would dispatch to them instead of blocking behind
        // first_group. Fire only once first_group has claimed its targets — the
        // scheduler occupies each worker's active lane synchronously during that
        // dispatch, so idle() here reflects it on this same thread.
        if (manager.get_worker_by_id(WorkerType::NEXT_LEVEL, 0)->idle() ||
            manager.get_worker_by_id(WorkerType::NEXT_LEVEL, 1)->idle()) {
            return;
        }
        if (published.exchange(true, std::memory_order_acq_rel)) return;
        second_group = orch.submit_next_level_group(
            C(91), {single_tensor_args(0x202, TensorArgType::OUTPUT), single_tensor_args(0x203, TensorArgType::OUTPUT)},
            cfg, {1, 2}
        );
        single_a = orch.submit_next_level(C(92), single_tensor_args(0x204, TensorArgType::OUTPUT), cfg, 0);
        single_c = orch.submit_next_level(C(93), single_tensor_args(0x205, TensorArgType::OUTPUT), cfg, 2);
        publication_done.set_value();
    };

    SubmitResult first_group = orch.submit_next_level_group(
        C(90), {single_tensor_args(0x200, TensorArgType::OUTPUT), single_tensor_args(0x201, TensorArgType::OUTPUT)},
        cfg, {0, 1}
    );
    ASSERT_EQ(publication_future.wait_for(std::chrono::seconds(3)), std::future_status::ready);
    worker_a.wait_running();
    worker_b.wait_running();
    EXPECT_EQ(worker_c.dispatched_count(), 0)
        << "the later single must not cross a group that appeared between dispatch phases";

    worker_a.complete();
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (worker_a.dispatched_count() < 2 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(worker_a.dispatched_count(), 2);
    EXPECT_EQ(worker_a.dispatched[1].callable_hash0, 92u);
    worker_a.complete();

    worker_b.complete();
    deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while ((worker_b.dispatched_count() < 2 || worker_c.dispatched_count() < 1) &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(worker_b.dispatched_count(), 2);
    ASSERT_EQ(worker_c.dispatched_count(), 1);
    EXPECT_EQ(worker_b.dispatched[1].callable_hash0, 91u);
    EXPECT_EQ(worker_c.dispatched[0].callable_hash0, 91u);
    worker_b.complete();
    worker_c.complete();

    deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (worker_c.dispatched_count() < 2 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(worker_c.dispatched_count(), 2);
    EXPECT_EQ(worker_c.dispatched[1].callable_hash0, 93u);
    worker_c.complete();

    wait_consumed(first_group.task_slot);
    wait_consumed(second_group.task_slot);
    wait_consumed(single_a.task_slot);
    wait_consumed(single_c.task_slot);
}

TEST_F(GroupSchedulerFixture, BlockedGroupRemainsReadyUntilWorkerCompletion) {
    auto running = orch.submit_next_level(C(78), single_tensor_args(0xFA, TensorArgType::OUTPUT), cfg, 0);
    worker_a.wait_running();
    EXPECT_TRUE(worker_a.is_running.load(std::memory_order_acquire));

    const uint64_t rounds_before_blocked_group = sched.dispatch_round_count();
    auto blocked = orch.submit_next_level_group(
        C(79), {single_tensor_args(0xFB, TensorArgType::OUTPUT), single_tensor_args(0xFC, TensorArgType::OUTPUT)}, cfg,
        {0, 1}
    );

    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (sched.dispatch_round_count() == rounds_before_blocked_group && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const uint64_t settled_rounds = sched.dispatch_round_count();
    ASSERT_GT(settled_rounds, rounds_before_blocked_group);
    EXPECT_EQ(S(blocked.task_slot).state.load(std::memory_order_acquire), TaskState::READY);

    worker_a.complete();
    deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while ((worker_a.dispatched_count() < 2 || worker_b.dispatched_count() < 1) &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ(worker_a.dispatched_count(), 2);
    EXPECT_EQ(worker_b.dispatched_count(), 1);
    worker_a.complete();
    worker_b.complete();

    wait_consumed(running.task_slot);
    wait_consumed(blocked.task_slot);
}

TEST_F(GroupSchedulerFixture, LaunchableGroupPrecedesConflictingSingles) {
    auto running_a = orch.submit_next_level(C(73), single_tensor_args(0xF4, TensorArgType::OUTPUT), cfg, 0);
    auto running_b = orch.submit_next_level(C(74), single_tensor_args(0xF5, TensorArgType::OUTPUT), cfg, 1);
    worker_a.wait_running();
    worker_b.wait_running();
    ASSERT_TRUE(worker_a.is_running.load());
    ASSERT_TRUE(worker_b.is_running.load());

    TaskArgs group_a = single_tensor_args(0xF6, TensorArgType::OUTPUT);
    TaskArgs group_b = single_tensor_args(0xF7, TensorArgType::OUTPUT);
    SubmitResult group;
    SubmitResult single_a;
    SubmitResult single_b;
    {
        std::lock_guard<std::mutex> scheduler_pause(sched.loop_mutex());
        group = orch.submit_next_level_group(C(75), {group_a, group_b}, cfg, {0, 1});
        single_a = orch.submit_next_level(C(76), single_tensor_args(0xF8, TensorArgType::OUTPUT), cfg, 0);
        single_b = orch.submit_next_level(C(77), single_tensor_args(0xF9, TensorArgType::OUTPUT), cfg, 1);
        worker_a.complete();
        worker_b.complete();
    }

    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while ((worker_a.dispatched_count() < 2 || worker_b.dispatched_count() < 2) &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(worker_a.dispatched_count(), 2);
    ASSERT_EQ(worker_b.dispatched_count(), 2);
    EXPECT_EQ(worker_a.dispatched[1].callable_hash0, 75u);
    EXPECT_EQ(worker_b.dispatched[1].callable_hash0, 75u);

    worker_a.complete();
    worker_b.complete();
    wait_consumed(group.task_slot);

    deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while ((worker_a.dispatched_count() < 3 || worker_b.dispatched_count() < 3) &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(worker_a.dispatched_count(), 3);
    ASSERT_EQ(worker_b.dispatched_count(), 3);
    EXPECT_EQ(worker_a.dispatched[2].callable_hash0, 76u);
    EXPECT_EQ(worker_b.dispatched[2].callable_hash0, 77u);
    worker_a.complete();
    worker_b.complete();

    wait_consumed(running_a.task_slot);
    wait_consumed(running_b.task_slot);
    wait_consumed(single_a.task_slot);
    wait_consumed(single_b.task_slot);
}

TEST_F(GroupSchedulerFixture, GroupFailureWaitsForRunningMembersThenConsumes) {
    TaskArgs a0 = single_tensor_args(0xC0, TensorArgType::OUTPUT);
    TaskArgs a1 = single_tensor_args(0xC1, TensorArgType::OUTPUT);
    auto res = orch.submit_next_level_group(C(42), {a0, a1}, cfg, {0, 1});
    TaskSlot slot = res.task_slot;

    worker_a.wait_running();
    worker_b.wait_running();

    worker_a.complete_with_error("member boom");
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
    while (!orch.run_failed(run_id) && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_TRUE(orch.run_failed(run_id));
    EXPECT_EQ(S(slot).state.load(), TaskState::RUNNING);

    worker_b.complete();
    wait_consumed(slot);
    EXPECT_EQ(S(slot).state.load(), TaskState::CONSUMED);
}

TEST_F(GroupSchedulerFixture, FailureRequestsCancellationOfSeparatelySubmittedRanks) {
    const auto first = orch.submit_next_level(C(42), single_tensor_args(0xC0, TensorArgType::OUTPUT), cfg, 0);
    const auto second = orch.submit_next_level(C(43), single_tensor_args(0xC1, TensorArgType::OUTPUT), cfg, 1);
    worker_a.wait_running();
    worker_b.wait_running();
    worker_a.complete_with_error("original rank failure 106");
    worker_b.wait_cancelled(run_id);
    EXPECT_EQ(S(second.task_slot).state.load(), TaskState::RUNNING);
    EXPECT_TRUE(orch.run_failed(run_id));
    worker_b.complete_with_error("peer cancellation 108");
    wait_consumed(first.task_slot);
    wait_consumed(second.task_slot);
}

TEST_F(GroupSchedulerFixture, CompletionRepairPreservesRunningPeersWhenOutcomesAreMissing) {
    TaskArgs a0 = single_tensor_args(0xC2, TensorArgType::OUTPUT);
    TaskArgs a1 = single_tensor_args(0xC3, TensorArgType::OUTPUT);
    auto res = orch.submit_next_level_group(C(43), {a0, a1}, cfg, {0, 1});
    TaskSlot slot = res.task_slot;

    worker_a.wait_running();
    worker_b.wait_running();
    {
        std::lock_guard<std::mutex> lk(S(slot).group_mu);
        ASSERT_EQ(S(slot).group_member_states.size(), 2u);
        ASSERT_EQ(S(slot).group_member_outcomes.size(), 2u);
        S(slot).group_member_outcomes.clear();
    }

    worker_a.complete_with_error("first member failed");
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    bool repaired = false;
    while (!repaired && std::chrono::steady_clock::now() < deadline) {
        {
            std::lock_guard<std::mutex> lk(S(slot).group_mu);
            repaired = S(slot).group_member_states.size() == 2u && S(slot).group_member_outcomes.size() == 2u &&
                       S(slot).group_member_states[0] == GroupMemberState::FAILED &&
                       S(slot).group_member_states[1] == GroupMemberState::RUNNING;
        }
        if (!repaired) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_TRUE(repaired) << "worker_done indexed mismatched group bookkeeping instead of repairing both vectors";
    EXPECT_EQ(S(slot).state.load(std::memory_order_acquire), TaskState::RUNNING)
        << "repair discarded a live peer and let group failure consume its slot early";

    worker_b.complete();
    wait_consumed(slot);
    EXPECT_EQ(S(slot).state.load(), TaskState::CONSUMED);
}

TEST_F(GroupSchedulerFixture, InvalidGroupIndexFailsAndConsumesGroup) {
    TaskArgs a0 = single_tensor_args(0xD0, TensorArgType::OUTPUT);
    TaskArgs a1 = single_tensor_args(0xD1, TensorArgType::OUTPUT);
    auto res = orch.submit_next_level_group(C(42), {a0, a1}, cfg, {0, 1});
    TaskSlot slot = res.task_slot;

    worker_a.wait_running();
    worker_b.wait_running();

    auto single_a = orch.submit_next_level(C(43), single_tensor_args(0xD2, TensorArgType::OUTPUT), cfg, 0);
    auto single_b = orch.submit_next_level(C(44), single_tensor_args(0xD3, TensorArgType::OUTPUT), cfg, 1);

    WorkerCompletion bad;
    bad.task_slot = slot;
    bad.group_index = 99;
    bad.outcome = EndpointOutcome::ENDPOINT_FAILURE;
    bad.error_message = "bad completion index";
    sched.worker_done(std::move(bad));

    wait_consumed(slot);
    EXPECT_EQ(S(slot).state.load(), TaskState::CONSUMED);

    worker_a.complete();
    worker_b.complete();

    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while ((worker_a.dispatched_count() < 2 || worker_b.dispatched_count() < 2) &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ(worker_a.dispatched_count(), 2);
    EXPECT_EQ(worker_b.dispatched_count(), 2);

    // The EXPECTs above already recorded the failure; this retry exists only
    // to unblock cleanup so a missing wake fails the test instead of hanging
    // the fixture in Scheduler::stop().
    if (worker_a.dispatched_count() < 2 || worker_b.dispatched_count() < 2) {
        sched.notify_ready();
        deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
        while ((worker_a.dispatched_count() < 2 || worker_b.dispatched_count() < 2) &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    if (worker_a.dispatched_count() >= 2) worker_a.complete();
    if (worker_b.dispatched_count() >= 2) worker_b.complete();
    wait_consumed(single_a.task_slot);
    wait_consumed(single_b.task_slot);
}

TEST_F(GroupSchedulerFixture, ExplicitTargetWithinEligibilityIsUsed) {
    TaskArgs args = single_tensor_args(0xE0, TensorArgType::OUTPUT);
    auto res = orch.submit_next_level(C(55), args, cfg, 1, {1});
    TaskSlot slot = res.task_slot;

    worker_b.wait_running();
    EXPECT_FALSE(worker_a.is_running.load());
    EXPECT_TRUE(worker_b.is_running.load());
    EXPECT_EQ(worker_a.dispatched_count(), 0);
    EXPECT_EQ(worker_b.dispatched_count(), 1);

    worker_b.complete();
    wait_consumed(slot);
}

TEST_F(GroupSchedulerFixture, BusyTargetDoesNotBlockAnotherWorkerQueue) {
    auto running_args = single_tensor_args(0xE4, TensorArgType::OUTPUT);
    auto running = orch.submit_next_level(C(62), running_args, cfg, 0);
    worker_a.wait_running();
    ASSERT_TRUE(worker_a.is_running.load());

    auto blocked_args = single_tensor_args(0xE5, TensorArgType::OUTPUT);
    auto blocked = orch.submit_next_level(C(63), blocked_args, cfg, 0);
    auto blocked_second_args = single_tensor_args(0xE8, TensorArgType::OUTPUT);
    auto blocked_second = orch.submit_next_level(C(67), blocked_second_args, cfg, 0);
    auto independent_args = single_tensor_args(0xE6, TensorArgType::OUTPUT);
    auto independent = orch.submit_next_level(C(64), independent_args, cfg, 1);

    worker_b.wait_running();
    ASSERT_TRUE(worker_b.is_running.load());
    EXPECT_EQ(worker_b.dispatched_count(), 1);
    EXPECT_EQ(worker_b.dispatched[0].callable_hash0, 64u);

    worker_b.complete();
    wait_consumed(independent.task_slot);
    worker_a.complete();

    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (worker_a.dispatched_count() < 2 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(worker_a.dispatched_count(), 2);
    EXPECT_EQ(worker_a.dispatched[1].callable_hash0, 63u);
    worker_a.complete();

    deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (worker_a.dispatched_count() < 3 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(worker_a.dispatched_count(), 3);
    EXPECT_EQ(worker_a.dispatched[2].callable_hash0, 67u);
    worker_a.complete();
    wait_consumed(running.task_slot);
    wait_consumed(blocked.task_slot);
    wait_consumed(blocked_second.task_slot);
}

TEST_F(GroupSchedulerFixture, DependencyReleaseUsesConsumerWorkerQueue) {
    auto producer_args = single_tensor_args(0xE7, TensorArgType::OUTPUT);
    auto producer = orch.submit_next_level(C(65), producer_args, cfg, 0);
    auto consumer_args = single_tensor_args(0xE7, TensorArgType::INPUT);
    auto consumer = orch.submit_next_level(C(66), consumer_args, cfg, 1);
    EXPECT_EQ(S(consumer.task_slot).state.load(), TaskState::PENDING);

    worker_a.wait_running();
    ASSERT_TRUE(worker_a.is_running.load());
    EXPECT_FALSE(worker_b.is_running.load());
    worker_a.complete();

    worker_b.wait_running();
    ASSERT_TRUE(worker_b.is_running.load());
    EXPECT_EQ(worker_b.dispatched[0].callable_hash0, 66u);
    worker_b.complete();
    wait_consumed(producer.task_slot);
    wait_consumed(consumer.task_slot);
}

// A producer that fails while its consumer is still being submitted. Wiring
// happens under each producer's fanout_mu, so the consumer is reachable from
// the failing producer's fanout list well before its own fanin/fanout counters
// are final — which is exactly what BUILDING marks. The poison must stop at the
// claim and leave the propagation to the submitting thread; running it from
// both sides releases every producer reference the consumer holds twice.
//
// The window is opened by holding the *second* producer's fanout_mu: submit
// wires the first producer, then parks on the second, and the failure is
// injected in between.
TEST_F(GroupSchedulerFixture, APoisonThatLandsMidSubmitLeavesThePropagationToSubmit) {
    auto failing = orch.submit_next_level(C(70), single_tensor_args(0xF100, TensorArgType::OUTPUT), cfg, 0);
    auto blocking = orch.submit_next_level(C(71), single_tensor_args(0xB200, TensorArgType::OUTPUT), cfg, 1);
    worker_a.wait_running();
    worker_b.wait_running();

    TaskArgs consumer_args;
    for (uint64_t key : {0xF100ULL, 0xB200ULL}) {
        Tensor t = wire_tensor(key);
        consumer_args.add_tensor(t, TensorArgType::INPUT);
    }

    std::unique_lock<std::mutex> parked(S(blocking.task_slot).fanout_mu);
    std::thread submitter([&] {
        (void)orch.submit_next_level(C(72), consumer_args, cfg, 2);
    });

    // Wired into `failing` and now parked on `blocking`: the exact window.
    TaskSlot consumer = INVALID_SLOT;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (consumer == INVALID_SLOT && std::chrono::steady_clock::now() < deadline) {
        std::lock_guard<std::mutex> lk(S(failing.task_slot).fanout_mu);
        if (!S(failing.task_slot).fanout_consumers.empty()) consumer = S(failing.task_slot).fanout_consumers[0];
    }
    ASSERT_NE(consumer, INVALID_SLOT) << "submit never reached the failing producer's fanout list";
    ASSERT_EQ(S(consumer).state.load(std::memory_order_acquire), TaskState::BUILDING);

    worker_a.complete_with_error("producer boom");
    while (S(consumer).state.load(std::memory_order_acquire) == TaskState::BUILDING &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(S(consumer).state.load(std::memory_order_acquire), TaskState::FAILED)
        << "the poison did not claim the consumer while it was building";

    parked.unlock();
    submitter.join();

    // One release per producer reference the consumer holds, from the one
    // thread that knows the wiring is final. `failing` reaches its threshold
    // (fanout_total 1 + the terminal self release) and no further.
    EXPECT_EQ(S(consumer).state.load(std::memory_order_acquire), TaskState::CONSUMED);
    EXPECT_EQ(S(failing.task_slot).fanout_released.load(std::memory_order_acquire), 2);
    EXPECT_EQ(S(blocking.task_slot).fanout_released.load(std::memory_order_acquire), 1);

    worker_b.complete();
    wait_consumed(blocking.task_slot);
}

TEST_F(GroupSchedulerFixture, TargetMustBeInEligibleEndpointSet) {
    TaskArgs args = single_tensor_args(0xE1, TensorArgType::OUTPUT);
    EXPECT_THROW((void)orch.submit_next_level(C(56), args, cfg, 0, {1}), std::invalid_argument);
}

TEST_F(GroupSchedulerFixture, UnknownEligibleWorkerIdIsRejectedBeforeScheduling) {
    TaskArgs args = single_tensor_args(0xE3, TensorArgType::OUTPUT);
    EXPECT_THROW((void)orch.submit_next_level(C(59), args, cfg, 99, {99}), std::invalid_argument);
}

TEST(SchedulerWorkerTargetTest, NextLevelTargetUsesWorkerIdNotVectorIndex) {
    TensorMap tm;
    Ring allocator;
    Scope scope;
    ReadyQueue rq_sub;
    NextLevelReadyQueues rq_next_level;
    Orchestrator orch;
    ControlledWorker worker_a;
    ControlledWorker worker_b;
    WorkerManager manager;
    Scheduler sched;
    CallConfig cfg;
    std::vector<TaskSlot> consumed_slots;
    std::mutex consumed_mu;

    allocator.init(/*heap_bytes=*/1ULL << 20);

    manager.add_next_level_endpoint(worker_a.endpoint(7));
    manager.add_next_level_endpoint(worker_b.endpoint(9));
    manager.start(
        &allocator,
        [&sched](WorkerCompletion completion) {
            sched.worker_done(std::move(completion));
        },
        [&orch](WorkerDispatch dispatch) {
            orch.mark_task_accepted(dispatch.task_slot);
        }
    );
    rq_next_level.reset(manager.next_level_worker_ids());
    orch.init(&tm, &allocator, &scope, &rq_sub, &rq_next_level, &manager, [&sched] {
        sched.notify_ready();
    });
    (void)orch.begin_run();

    Scheduler::Config c;
    c.ring = &allocator;
    c.ready_sub_queue = &rq_sub;
    c.ready_next_level_queues = &rq_next_level;
    c.manager = &manager;
    c.enqueue_ready_cb = [&orch](TaskSlot slot) {
        orch.enqueue_ready(slot);
    };
    c.on_consumed_cb = [&orch, &consumed_slots, &consumed_mu](TaskSlot s) {
        orch.on_consumed(s);
        std::lock_guard<std::mutex> lk(consumed_mu);
        consumed_slots.push_back(s);
    };
    c.on_task_failed_cb = [&orch](TaskSlot s, const std::string &message) {
        orch.report_task_error(s, message);
    };
    sched.start(c);

    auto wait_consumed_slot = [&consumed_slots, &consumed_mu](TaskSlot slot) {
        bool consumed = false;
        auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1000);
        while (std::chrono::steady_clock::now() < deadline) {
            {
                std::lock_guard<std::mutex> lk(consumed_mu);
                consumed = std::find(consumed_slots.begin(), consumed_slots.end(), slot) != consumed_slots.end();
            }
            if (consumed) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        EXPECT_TRUE(consumed);
    };

    TaskArgs args = single_tensor_args(0xE2, TensorArgType::OUTPUT);
    auto res = orch.submit_next_level(C(58), args, cfg, 9);

    worker_b.wait_running();
    EXPECT_FALSE(worker_a.is_running.load());
    EXPECT_TRUE(worker_b.is_running.load());
    EXPECT_EQ(worker_a.dispatched_count(), 0);
    EXPECT_EQ(worker_b.dispatched_count(), 1);

    if (worker_a.is_running.load()) worker_a.complete();
    if (worker_b.is_running.load()) worker_b.complete();

    wait_consumed_slot(res.task_slot);

    TaskArgs a0 = single_tensor_args(0xE6, TensorArgType::OUTPUT);
    TaskArgs a1 = single_tensor_args(0xE7, TensorArgType::OUTPUT);
    auto group_res = orch.submit_next_level_group(C(61), {a0, a1}, cfg, {7, 9}, {{7}, {9}});

    worker_a.wait_running();
    worker_b.wait_running();
    EXPECT_TRUE(worker_a.is_running.load());
    EXPECT_TRUE(worker_b.is_running.load());
    EXPECT_EQ(worker_a.dispatched_count(), 1);
    EXPECT_EQ(worker_b.dispatched_count(), 2);

    worker_a.complete();
    worker_b.complete();
    wait_consumed_slot(group_res.task_slot);

    sched.stop();
    manager.stop();
    allocator.shutdown();
}

TEST_F(GroupSchedulerFixture, RemoteSidecarRejectsLocalEndpointEligibility) {
    TaskArgs args;
    Tensor tensor = wire_tensor(0);
    args.add_tensor(tensor, TensorArgType::OUTPUT);

    RemoteTaskArgsSidecar sidecar;
    sidecar.tensors.resize(1);
    sidecar.tensors[0].present = true;
    sidecar.tensors[0].desc.address_space = RemoteAddressSpace::REMOTE_DEVICE;
    sidecar.tensors[0].desc.owner_worker_id = 7;
    sidecar.tensors[0].desc.buffer_id = 11;
    sidecar.tensors[0].desc.generation = 1;
    sidecar.tensors[0].desc.nbytes = 1;

    EXPECT_THROW((void)orch.submit_next_level(C(57), args, cfg, 0, {0}, sidecar), std::invalid_argument);
}

// ===========================================================================
// Directed NEXT_LEVEL and shared SUB queues do not block each other. Covered
// here with one worker of each type: a SUB task submitted while the exact
// NEXT_LEVEL target is busy must still dispatch immediately.
// ===========================================================================

struct MixedTypeSchedulerFixture : public ::testing::Test {
    TensorMap tm;
    Ring allocator;
    Scope scope;
    ReadyQueue rq_sub;
    NextLevelReadyQueues rq_next_level;
    Orchestrator orch;
    ControlledWorker next_level_worker;
    ControlledWorker sub_worker;
    WorkerManager manager;
    Scheduler sched;
    CallConfig cfg;
    RunId run_id{INVALID_RUN_ID};

    std::vector<TaskSlot> consumed_slots;
    std::mutex consumed_mu;

    TaskSlotState &S(TaskSlot id) { return *allocator.slot_state(id); }

    void SetUp() override {
        allocator.init(/*heap_bytes=*/1ULL << 20);

        manager.add_next_level_endpoint(next_level_worker.endpoint(0));
        manager.add_sub_endpoint(sub_worker.endpoint(0, true));
        manager.start(
            &allocator,
            [this](WorkerCompletion completion) {
                sched.worker_done(std::move(completion));
            },
            [this](WorkerDispatch dispatch) {
                orch.mark_task_accepted(dispatch.task_slot);
            }
        );
        rq_next_level.reset(manager.next_level_worker_ids());
        orch.init(&tm, &allocator, &scope, &rq_sub, &rq_next_level, &manager, [this] {
            sched.notify_ready();
        });
        run_id = orch.begin_run();

        Scheduler::Config c;
        c.ring = &allocator;
        c.ready_sub_queue = &rq_sub;
        c.ready_next_level_queues = &rq_next_level;
        c.manager = &manager;
        c.enqueue_ready_cb = [this](TaskSlot slot) {
            orch.enqueue_ready(slot);
        };
        // Same gate Worker::start installs: an active run that is also the
        // EXECUTING FIFO head and still owns its pipeline lease. Testing
        // against the weaker active_run_id() would let a slot dispatch here
        // that production refuses.
        c.active_run_cb = [this] {
            return orch.dispatchable_run_id();
        };
        c.on_consumed_cb = [this](TaskSlot s) {
            orch.on_consumed(s);
            std::lock_guard<std::mutex> lk(consumed_mu);
            consumed_slots.push_back(s);
        };
        c.on_task_failed_cb = [this](TaskSlot s, const std::string &message) {
            orch.report_task_error(s, message);
        };
        sched.start(c);
    }

    void TearDown() override {
        next_level_worker.drain();
        sub_worker.drain();
        sched.stop();
        manager.stop();
        allocator.shutdown();
    }

    bool is_consumed(TaskSlot slot) {
        std::lock_guard<std::mutex> lk(consumed_mu);
        for (TaskSlot s : consumed_slots)
            if (s == slot) return true;
        return false;
    }

    void wait_consumed(TaskSlot slot, int timeout_ms = 500) {
        auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (std::chrono::steady_clock::now() < deadline) {
            if (is_consumed(slot)) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        FAIL() << "Timed out waiting for slot " << slot << " to be consumed";
    }
};

TEST_F(MixedTypeSchedulerFixture, SubTaskDispatchesWhileNextLevelPoolSaturated) {
    // Submit a next-level task; the only chip worker begins running it and
    // stays blocked until we call complete() on it.
    auto chip_args = single_tensor_args(0xAAA, TensorArgType::OUTPUT);
    auto chip = orch.submit_next_level(C(20), chip_args, cfg, 0);
    next_level_worker.wait_running();
    ASSERT_TRUE(next_level_worker.is_running.load());

    // Now submit a sub task while the chip pool is saturated. With a single
    // shared ready queue this would block behind any next-level task sitting
    // in worker 0's directed FIFO. The independent shared SUB queue must
    // dispatch immediately to the idle SUB worker.
    auto sub_args = single_tensor_args(0xBBB, TensorArgType::OUTPUT);
    auto sub = orch.submit_sub(C(7), sub_args);

    sub_worker.wait_running();
    EXPECT_TRUE(sub_worker.is_running.load());
    EXPECT_TRUE(next_level_worker.is_running.load()) << "chip worker must still be busy";

    // Complete the sub task first; it reaches CONSUMED while the chip task
    // is still running -- demonstrating independent queue dispatch.
    sub_worker.complete();
    wait_consumed(sub.task_slot);
    EXPECT_FALSE(is_consumed(chip.task_slot));

    next_level_worker.complete();
    wait_consumed(chip.task_slot);
}

TEST_F(MixedTypeSchedulerFixture, BusySubWorkerRequeuesWithinTheActiveRun) {
    auto first = orch.submit_sub(C(8), single_tensor_args(0xC01, TensorArgType::OUTPUT));
    sub_worker.wait_running();
    ASSERT_TRUE(sub_worker.is_running.load());

    auto second = orch.submit_sub(C(9), single_tensor_args(0xC02, TensorArgType::OUTPUT));
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    EXPECT_EQ(sub_worker.dispatched_count(), 1);

    sub_worker.complete();
    wait_consumed(first.task_slot);
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (sub_worker.dispatched_count() < 2 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(sub_worker.dispatched_count(), 2);
    EXPECT_TRUE(sub_worker.is_running.load());

    sub_worker.complete();
    wait_consumed(second.task_slot);
}

TEST_F(GroupSchedulerFixture, GroupDependencyChain) {
    // Group A (2 workers) produces an OUTPUT at key 0xCAFE.
    // Task B reads INPUT at the same key -- depends on group A.
    TaskArgs a0 = single_tensor_args(0xCAFE, TensorArgType::OUTPUT);
    TaskArgs a1 = single_tensor_args(0xCAFE, TensorArgType::OUTPUT);
    auto a = orch.submit_next_level_group(C(42), {a0, a1}, cfg, {0, 1});

    auto args_b = single_tensor_args(0xCAFE, TensorArgType::INPUT);
    auto b = orch.submit_next_level(C(42), args_b, cfg, 0);
    EXPECT_EQ(S(b.task_slot).state.load(), TaskState::PENDING);

    worker_a.wait_running();
    worker_b.wait_running();
    worker_a.complete();
    worker_b.complete();

    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (worker_a.dispatched_count() + worker_b.dispatched_count() < 3 &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    int total = worker_a.dispatched_count() + worker_b.dispatched_count();
    EXPECT_EQ(total, 3);  // 2 from group A + exactly 1 downstream dispatch

    if (worker_a.is_running.load()) worker_a.complete();
    if (worker_b.is_running.load()) worker_b.complete();
    wait_consumed(b.task_slot);
    (void)a;  // suppress unused
}
