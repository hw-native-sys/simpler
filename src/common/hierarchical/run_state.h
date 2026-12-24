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

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "../worker/runtime_c_api.h"
#include "buffer_index.h"

using RunId = uint64_t;
static constexpr RunId INVALID_RUN_ID = 0;
using TaskSlot = int32_t;

// Admission reserves a generation-safe pipeline slot before graph construction.
// Closing the graph publishes PREPARED. The FIFO head enters EXECUTING; eligible
// prepared successors may join its native stream after resource admission.
enum class RunPhase : int32_t {
    RESERVED = 0,
    BUILDING = 1,
    PREPARED = 2,
    EXECUTING = 3,
    COMPLETED = 4,
    FAILED = 5,
};

// A predecessor's outer callback may outlive its native run. Each held
// successor shares only this identity, independent of the run's lifetime.
class CompletionCallbackThread : public std::enable_shared_from_this<CompletionCallbackThread> {
public:
    void set_active(bool active) { owner_.store(active ? std::this_thread::get_id() : std::thread::id{}); }
    bool is_current() const { return owner_.load() == std::this_thread::get_id(); }

private:
    std::atomic<std::thread::id> owner_{std::thread::id{}};
};

// A live allocation or a slow consumer can leave holes between retired tasks.
// Keep disjoint, half-open intervals without recycling an id.
class TaskIntervals {
public:
    void insert(TaskSlot slot) {
        auto next = ranges_.upper_bound(slot);
        if (next != ranges_.begin()) {
            auto prev = std::prev(next);
            if (prev->second > slot) return;
            if (prev->second == slot) {
                ++prev->second;
                if (next != ranges_.end() && next->first == slot + 1) {
                    prev->second = next->second;
                    ranges_.erase(next);
                }
                return;
            }
        }
        auto range = ranges_.emplace_hint(next, slot, slot + 1);
        if (next != ranges_.end() && next->first == slot + 1) {
            range->second = next->second;
            ranges_.erase(next);
        }
    }
    bool contains(TaskSlot slot) const {
        auto next = ranges_.upper_bound(slot);
        return next != ranges_.begin() && slot < std::prev(next)->second;
    }
    bool empty() const { return ranges_.empty(); }

private:
    std::map<TaskSlot, TaskSlot> ranges_;
};

// A submission can outlive its thread and the reuse of that thread's OS ID.
class SubmitterThread {
public:
    void record() noexcept;
    bool is_current() const noexcept;

private:
    uint64_t token_{0};
};

struct MailboxEndpointIdentity {
    uint32_t magic{0};
    uint32_t kind{0};
    uint32_t op{0};
    uint32_t device_id{0};
    uint64_t provider_resource_id{0};
};

struct RunState {
    RunState(RunId run_id, PipelineSlotLease slot_lease) :
        id(run_id),
        lease(slot_lease) {}

    // Protected by runs_mu_; immutable after resource_sealed. Rank is diagnostic:
    // aliases on different endpoints still name the same canonical backing.
    struct TensorResource {
        TensorByteRange bytes{};
        int32_t rank{-1};
        bool write{true};

        void include(const TensorResource &other) {
            bytes.begin = std::min(bytes.begin, other.bytes.begin);
            bytes.end = std::max(bytes.end, other.bytes.end);
            write |= other.write;
            if (rank != other.rank) rank = -1;
        }
    };
    // Per-backing envelope bounds repeated authorization checks linearly in
    // the number of backings, not the number of submitted argument pairs.
    BufferIndex<TensorResource> tensor_resources;
    std::vector<uint64_t> domain_resources;
    // Nonempty only for retained runs with one eligible callable per participating chip.
    std::vector<int32_t> ordered_chips;
    // Direct MPI binds the same creator, domain and generation on each participating chip.
    using DomainIdentity = std::tuple<std::array<uint8_t, 8>, uint64_t, uint64_t>;
    std::optional<DomainIdentity> ordered_mpi_domain;
    // L3 snapshots the declaration before handing off the run. The Scheduler
    // validates it against the registered dependency graph at FIFO close.
    struct ResourceDeclaration {
        bool complete;
        bool retained;
        std::optional<DomainIdentity> mpi_domain;
    };
    std::optional<ResourceDeclaration> declaration;
    bool has_next_level_group{false};
    bool used_direct_control{false};
    // Exact L3 target of a sealed, single-call graph. Protected by runs_mu_.
    std::optional<int32_t> single_subtree;
    std::atomic<bool> activation_held{false};
    std::shared_ptr<CompletionCallbackThread> predecessor_callback;
    // A gate can require progress from either the builder or its predecessor's callback.
    // Close can still be queued after this thread has returned to the caller.
    std::atomic<std::thread::id> builder{std::thread::id{}};
    std::vector<std::weak_ptr<RunState>> success_fences;
    bool enqueue_before_success{false};
    bool resource_sealed{false};
    bool resources_complete{false};
    bool native_resources_complete{true};
    bool has_chunked_transfer{false};

    RunId id{INVALID_RUN_ID};
    // Written only while holding both the Orchestrator's `runs_mu_` and this
    // run's `completion_mu`, so a reader holding either sees a whole value.
    // Generation zero means no native pipeline slot is held.
    PipelineSlotLease lease{};
    PipelineSlotLease group_lease{};
    // Protected by runs_mu_. A retired run can still owe a result.
    bool execution_retired{false};
    // Scheduler-only. Allocations and SUB tasks never occupy a chip queue.
    std::unordered_map<int32_t, TaskSlot> last_task_by_chip;
    TaskSlot record_chip_submission(TaskSlot slot, const std::vector<int32_t> &targets);
    std::atomic<RunPhase> phase{RunPhase::RESERVED};
    std::atomic<int32_t> active_tasks{0};
    std::atomic<int32_t> pending_accepts{0};
    // Explicit observation is a run-lifetime demand, including tasks not yet
    // dispatched when the waiter arrives. Publication reads it once per entry.
    std::atomic<bool> observation_requested{false};
    SubmitterThread submitter;  // Fixed before Run publication.
    std::atomic<bool> parent_cancel_requested{false};
    std::mutex cancel_sweep_mu;
    mutable std::mutex completion_mu;
    std::condition_variable completion_cv;
    std::exception_ptr first_error;
    std::exception_ptr submit_build_error;  // Synchronous builder failure, even if caught by the callback.
    std::exception_ptr registration_error;  // Scheduler only. Later registrations cannot use partial edges.
    TaskIntervals issued;                   // Builder only. Does not borrow producer storage.
    TaskIntervals retired;                  // Scheduler only. Also invalidates the whole-run resource proof.
    size_t consumed_count{0};
    bool reclaim_queued{false};
    std::vector<TaskSlot> task_slots;
    bool submission_closed{false};
    bool submission_failed{false};
    bool cancel_cleanup_failed{false};  // Protected by completion_mu. Resources remain owned until teardown.
    bool l2_draining{false};            // Protected by completion_mu, independent of which task failed first.
    // Separate from the first exception. Each failed completion may identify another allocation.
    struct EndpointFailure {
        MailboxEndpointIdentity identity;
        std::string message;
    };
    std::vector<EndpointFailure> endpoint_failures;  // Protected by completion_mu.
    // Protected by completion_mu. Physical ends release execution admission;
    // semantic active_tasks and IO references remain until normal delivery.
    size_t pending_physical_tasks{0};
    // When this run reached a terminal phase. `node.post_fence_retirement`
    // measures from here to the end of release_run, the only work this process
    // does outside every other span.
    int64_t trace_terminal_ns{0};
};
