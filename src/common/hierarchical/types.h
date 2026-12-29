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
 * Distributed runtime — shared scheduling types.
 *
 * Every level in the hierarchy (L3 HostWorker, L4, L5, …) runs the same
 * scheduling engine.  This header defines:
 *   - WorkerType / TaskState enumerations
 *   - TaskSlotState: per-task scheduling bookkeeping and argument storage
 *   - ReadyQueue: Orch→Scheduler notification channel
 *
 * Local mailboxes carry the callable digest and either explicit arguments
 * or a reference to a shared CHIP template. The child selects its logical
 * rank and resolves the digest to a target-private execution slot.
 */

#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../task_interface/call_config.h"
#include "../task_interface/task_args_wire.h"
#include "../worker/runtime_c_api.h"
#include "buffer_index.h"

// =============================================================================
// TensorKey — compound key for TensorMap dependency tracking
// =============================================================================

enum class TensorAddressKind : int32_t {
    LOCAL_HOST = 0,
    LOCAL_CHILD = 1,
    REMOTE_BUFFER = 2,
    HOST_INLINE = 3,
};

struct TensorKey {
    uint64_t owner_instance_id;
    int32_t worker_id;  // -1 = host; non-negative values are NEXT_LEVEL worker ids
    TensorAddressKind address_kind{TensorAddressKind::LOCAL_HOST};
    int32_t owner_worker_id{-1};
    uint64_t buffer_id{0};
    uint64_t generation{0};
    uint64_t offset_begin{0};

    static TensorKey local_host(const CanonicalIdentity &identity) {
        TensorKey key{};
        static_assert(sizeof(key.owner_instance_id) == sizeof(identity.owner_instance_id));
        std::memcpy(&key.owner_instance_id, identity.owner_instance_id, sizeof(key.owner_instance_id));
        key.worker_id = -1;
        key.buffer_id = identity.buffer_id;
        key.generation = identity.generation;
        return key;
    }
    static TensorKey local_child(const CanonicalIdentity &identity, int32_t worker_id) {
        TensorKey key = local_host(identity);
        key.address_kind = TensorAddressKind::LOCAL_CHILD;
        key.worker_id = worker_id;
        return key;
    }
    static TensorKey remote_buffer(
        TensorAddressKind address_kind, int32_t owner_worker_id, uint64_t buffer_id, uint64_t generation,
        uint64_t offset_begin
    ) {
        TensorKey key{};
        key.worker_id = -1;
        key.address_kind = address_kind;
        key.owner_worker_id = owner_worker_id;
        key.buffer_id = buffer_id;
        key.generation = generation;
        key.offset_begin = offset_begin;
        return key;
    }

    bool operator==(const TensorKey &o) const {
        return owner_instance_id == o.owner_instance_id && worker_id == o.worker_id && address_kind == o.address_kind &&
               owner_worker_id == o.owner_worker_id && buffer_id == o.buffer_id && generation == o.generation &&
               offset_begin == o.offset_begin;
    }
};

struct TensorKeyHash {
    size_t operator()(const TensorKey &k) const {
        size_t h = std::hash<uint64_t>{}(k.owner_instance_id);
        auto mix = [&h](size_t v) {
            h ^= v + 0x9e3779b9 + (h << 6) + (h >> 2);
        };
        mix(std::hash<int>{}(k.worker_id));
        mix(std::hash<int>{}(static_cast<int>(k.address_kind)));
        mix(std::hash<int>{}(k.owner_worker_id));
        mix(std::hash<uint64_t>{}(k.buffer_id));
        mix(std::hash<uint64_t>{}(k.generation));
        mix(std::hash<uint64_t>{}(k.offset_begin));
        return h;
    }
};

// =============================================================================
// Constants
// =============================================================================

// User-visible scope-nesting cap. Matches L2 CHIP_MAX_SCOPE_DEPTH.
static constexpr int32_t MAX_SCOPE_DEPTH = 64;

// Number of independent HeapRing layers inside Ring. Scope depth maps
// to ring index via `min(depth, MAX_RING_DEPTH - 1)` (L2-style);
// scopes deeper than MAX_RING_DEPTH share the innermost ring.
// Matches L2's CHIP_MAX_RING_DEPTH (Strict-1).
static constexpr int32_t MAX_RING_DEPTH = 4;

static constexpr int32_t INVALID_SLOT = -1;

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
    // Protected by completion_mu. Physical ends release execution admission;
    // semantic active_tasks and IO references remain until normal delivery.
    size_t pending_physical_tasks{0};
    // When this run reached a terminal phase. `node.post_fence_retirement`
    // measures from here to the end of release_run, the only work this process
    // does outside every other span.
    int64_t trace_terminal_ns{0};
};

// =============================================================================
// Task slot index type
// =============================================================================

static constexpr size_t CALLABLE_HASH_DIGEST_SIZE = 32;

enum class CallableKind : int32_t {
    CHIP_CALLABLE = 1,
    PYTHON_SERIALIZED = 2,
    PYTHON_IMPORT = 3,
};

enum class TargetNamespace : int32_t {
    LOCAL_CHIP = 1,
    LOCAL_PYTHON = 2,
    REMOTE_TASK_DISPATCHER = 3,
};

struct CallableIdentity {
    std::array<uint8_t, CALLABLE_HASH_DIGEST_SIZE> digest{};
    CallableKind kind{CallableKind::CHIP_CALLABLE};
    TargetNamespace target_namespace{TargetNamespace::LOCAL_CHIP};
};

// =============================================================================
// WorkerType
// =============================================================================

enum class WorkerType : int32_t {
    NEXT_LEVEL = 0,  // Next-level Worker (L3→ChipWorker, L4→Worker(L3), …)
    SUB = 1,         // SubWorker: fork/shm Python function
};

// =============================================================================
// TaskState
// =============================================================================

enum class TaskState : int32_t {
    FREE = 0,       // slot not in use
    PENDING = 1,    // waiting for fanin dependencies
    READY = 2,      // all fanins satisfied, in ready queue
    RUNNING = 3,    // dispatched to a worker
    COMPLETED = 4,  // worker finished, outputs may still be referenced
    FAILED = 5,     // worker failed or a producer poisoned this slot
    CONSUMED = 6,   // all references released, slot may be reused
    // The builder is filling the payload, or its command has not yet
    // published a complete set of edges. Cancellation can unwind either.
    BUILDING = 7,
};

enum class EndpointOutcome : int32_t {
    SUCCESS = 0,
    TASK_FAILURE = 1,
    ENDPOINT_FAILURE = 2,
    SKIPPED = 3,
};

enum class RemoteAddressSpace : int32_t {
    HOST_INLINE = 1,
    REMOTE_DEVICE = 2,
    REMOTE_WINDOW = 3,
    UB_LDST = 4,
};

// RemoteBufferHandle combines wire-visible identity/mapping metadata
// (`worker_id`, `owner_worker_id`, `buffer_id`, `generation`, `import_id`,
// `address_space`, `nbytes`, `offset`, `remote_addr`, `rkey_or_token`,
// `ub_ldst_va`, `access_flags`) with parent-local lifecycle state (`released`,
// `live_slot_refs`). Keep wire formats in remote_wire.cpp explicit; do not
// serialize this struct by raw POD copy.
struct RemoteBufferHandle {
    int32_t worker_id{-1};
    int32_t owner_worker_id{-1};
    uint64_t buffer_id{0};
    uint64_t generation{0};
    uint64_t import_id{0};
    RemoteAddressSpace address_space{RemoteAddressSpace::REMOTE_DEVICE};
    uint64_t nbytes{0};
    uint64_t offset{0};
    uint64_t remote_addr{0};
    uint64_t rkey_or_token{0};
    uint64_t ub_ldst_va{0};
    uint32_t access_flags{0};
    bool released{false};
    int32_t live_slot_refs{0};
};

struct RemoteBufferExport {
    int32_t owner_worker_id{-1};
    uint64_t buffer_id{0};
    uint64_t generation{0};
    RemoteAddressSpace address_space{RemoteAddressSpace::REMOTE_WINDOW};
    uint64_t offset{0};
    uint64_t nbytes{0};
    uint64_t export_id{0};
    uint64_t remote_addr{0};
    uint64_t rkey_or_token{0};
    uint64_t ub_ldst_va{0};
    uint32_t access_flags{0};
    std::string transport_profile;
    std::vector<uint8_t> transport_descriptor;
};

struct RemoteTensorDesc {
    RemoteAddressSpace address_space{RemoteAddressSpace::REMOTE_DEVICE};
    int32_t owner_worker_id{-1};
    uint64_t buffer_id{0};
    uint64_t offset{0};
    uint64_t nbytes{0};
    uint64_t remote_addr{0};
    uint64_t rkey_or_token{0};
    uint64_t generation{0};
    uint64_t inline_payload_offset{0};
    uint64_t inline_payload_len{0};
    uint64_t flags{0};
};

struct RemoteTensorRef {
    RemoteBufferHandle handle{};
    uint64_t offset{0};
    std::vector<uint32_t> shape;
    DataType dtype{DataType::FLOAT32};
};

struct RemoteTensorSidecar {
    bool present{false};
    RemoteTensorDesc desc{};
};

struct DomainContextBinding {
    std::array<uint8_t, 8> owner_instance_id{};
    uint64_t domain_id{0};
    uint64_t generation{0};
    uint32_t domain_rank{0};
    uint32_t scalar_index{0};
};

// Mixed SUB pools assign one endpoint per member at dispatch. Each cost
// includes only staged copies, never the imported Host views.
struct SubHostCost {
    size_t member;
    size_t local;
    size_t copy;
};

struct RemoteTaskArgsSidecar {
    std::vector<RemoteTensorSidecar> tensors;
    std::vector<uint8_t> inline_payload;
    std::vector<DomainContextBinding> domain_contexts;
    // Sender-local only. Run pins keep these descriptors valid through dispatch.
    int host_socket{-1};
    std::vector<int> host_fds;
    // The first member carries the whole group's reservation, consumed once by Scheduler.
    bool prepare_host{false};
    size_t stage_bytes{0};
    std::vector<SubHostCost> sub_costs;
    static constexpr size_t STAGE_BUDGET = 2ULL * 1024 * 1024 * 1024;

    bool empty() const {
        if (!inline_payload.empty() || !domain_contexts.empty()) return false;
        for (const auto &tensor : tensors) {
            if (tensor.present) return false;
        }
        return true;
    }

    void clear() {
        tensors.clear();
        inline_payload.clear();
        domain_contexts.clear();
        host_socket = -1;
        host_fds.clear();
        prepare_host = false;
        stage_bytes = 0;
        sub_costs.clear();
    }
};

class PosixShmHolder;

enum class GroupMemberState : int32_t {
    NOT_DISPATCHED = 0,
    RUNNING = 1,
    SUCCESS = 2,
    FAILED = 3,
    SKIPPED = 4,
};

struct WorkerCompletion {
    TaskSlot task_slot{INVALID_SLOT};
    int32_t group_index{0};
    EndpointOutcome outcome{EndpointOutcome::SUCCESS};
    std::string error_message;
    /** Which endpoint reported this, for a figure that is per endpoint. */
    int32_t worker_id{-1};
    /**
     * Run-resource sets that endpoint reports it can hold, or 0 for no report.
     *
     * A count of identities, never a byte figure. Physical END carries an
     * atomic snapshot while the child retains the entry; semantic terminal
     * transfers ownership of the entry and its final capacity report.
     */
    uint32_t admissible_run_resource_sets{0};
    // Route loss wakes waiters but cannot return the run's physical lease.
    bool execution_unconfirmed{false};
    // This endpoint's share of the reservation still held until tree teardown.
    size_t retained_stage_bytes{0};
    bool l2_draining{false};
};

// One task's terminal result, independent of its ring slot's lifetime.
// Task slots and Python handles share native ownership. Retiring a slot on
// the Scheduler must never acquire the GIL while holding a registry lock.
class TaskCompletion : public std::enable_shared_from_this<TaskCompletion> {
public:
    void attach(const std::shared_ptr<RunState> &run);
    bool done() const;
    bool wait(std::optional<double> timeout) const;
    void succeed();
    void fail(const std::string &message);
    void fail(std::exception_ptr error);

    // The test observer runs under mutex_ in the selected wait branch.
    enum class WaitPath { Poll, Block, Timed };
    bool wait_for_test(std::optional<double> timeout, const std::function<void(WaitPath)> &on_wait) const;

private:
    template <typename OnWait>
    bool wait_impl(std::optional<double> timeout, const OnWait &on_wait) const;
    void publish(std::exception_ptr error);

    mutable std::mutex mutex_;
    mutable std::condition_variable ready_;
    std::weak_ptr<RunState> gated_run_;
    bool attached_{false};
    SubmitterThread submitter_;
    std::atomic<bool> done_{false};
    std::exception_ptr error_;
};

// =============================================================================
// TaskSlotState — per-task scheduling bookkeeping
// =============================================================================
//
// Stores the submitted TaskArgs directly. Dispatch builds a TaskArgsView on
// demand via `args_view(i)` and encodes it into the mailbox blob via
// write_blob; the child decodes with read_blob. There is no separate
// dispatch carrier struct — the slot itself is the dispatch state.

// A range in a child worker's shared H2D source mapping.
struct ProgramInputRange {
    ProgramInputRange(size_t first, size_t limit) :
        begin(first),
        end(limit) {}

    const size_t begin;
    const size_t end;

    bool reusable() const noexcept { return state_.load(std::memory_order_acquire) == State::REUSABLE; }

private:
    friend class ProgramInputLease;
    enum class State { ACTIVE, REUSABLE, QUARANTINED };
    std::atomic<State> state_{State::ACTIVE};
};

// The task's sole lease publishes reclamation when its owner drops it. The
// pool retains the range independently, including failed native readers.
class ProgramInputLease {
public:
    ProgramInputLease() noexcept = default;
    explicit ProgramInputLease(std::shared_ptr<ProgramInputRange> range) noexcept :
        range_(std::move(range)) {}
    ~ProgramInputLease() { release(); }

    ProgramInputLease(const ProgramInputLease &) = delete;
    ProgramInputLease &operator=(const ProgramInputLease &) = delete;
    ProgramInputLease(ProgramInputLease &&) noexcept = default;
    ProgramInputLease &operator=(ProgramInputLease &&other) noexcept {
        if (this != &other) {
            release();
            range_ = std::move(other.range_);
        }
        return *this;
    }

    explicit operator bool() const noexcept { return static_cast<bool>(range_); }
    size_t begin() const noexcept { return range_->begin; }

    void quarantine() noexcept {
        // A failed endpoint may return before native readers have stopped.
        if (range_) range_->state_.store(ProgramInputRange::State::QUARANTINED, std::memory_order_release);
    }

private:
    void release() noexcept {
        if (!range_) return;
        auto expected = ProgramInputRange::State::ACTIVE;
        // The allocator's acquire read observes last use only for successful
        // completion or an unpublished task. Quarantined ranges stay pinned.
        range_->state_.compare_exchange_strong(
            expected, ProgramInputRange::State::REUSABLE, std::memory_order_release, std::memory_order_relaxed
        );
    }

    std::shared_ptr<ProgramInputRange> range_;
};

// Filled once in the reserved ring node, then transferred by id. Dispatch
// borrows these arguments until every published endpoint has drained.
struct TaskSubmission {
    RunId run_id{INVALID_RUN_ID};
    // Exact worker id for each member, or empty for an untargeted SUB task.
    std::vector<int32_t> target_worker_ids;

    int32_t target_worker_id(int32_t i) const { return target_worker_ids.at(static_cast<size_t>(i)); }

    std::shared_ptr<TaskCompletion> completion;

    // --- Task data (stored on parent heap, lives until slot CONSUMED) ---
    WorkerType worker_type{WorkerType::NEXT_LEVEL};
    // Stable callable identity submitted by the parent. Child-local integer
    // execution slots stay private to the target process.
    CallableIdentity callable{};
    CallConfig config{};  // NEXT_LEVEL diagnostics and calendar PGO mode

    // Local CHIP templates share one immutable payload. Other submissions
    // carry a single TaskArgs or one explicit TaskArgs per group member.
    std::shared_ptr<PosixShmHolder> group_payload;
    // Empty or indexed by logical rank, independently of physical worker id.
    std::vector<ProgramInputLease> input_packs;
    TaskArgs task_args;
    std::vector<TaskArgs> task_args_list;
    bool is_group_{false};
    RemoteTaskArgsSidecar remote_sidecar;
    std::vector<RemoteTaskArgsSidecar> remote_sidecars;
};

struct TaskSlotState : TaskSubmission {
    std::atomic<TaskState> state{TaskState::FREE};
    PipelineSlotLease pipeline_lease{};
    // After publication Ring::slots_mu_ protects physical END, including
    // terminal-only endpoints and the fallback for unlaunched members.
    size_t pending_ends{0};
    std::vector<uint8_t> ended_members;  // Groups only.
    // The preceding Group on these chips. Only a real Device edge retains it.
    TaskSlot queued_after{INVALID_SLOT};
    // Scheduler only. At most one local FIFO successor can deliver its
    // output while this producer still awaits its own final result.
    TaskSlot delivered_consumer{INVALID_SLOT};

    // --- Fanin ---
    // Finalized by the Scheduler before dispatch or any fanin release.
    std::atomic<int32_t> fanin_count{0};
    std::atomic<int32_t> fanin_released{0};  // one credit per satisfied dependency

    // Set when a BUILDING failure interrupts registration, and by
    // cancellation when it claims a PENDING or READY slot itself. Fallible
    // preparation happens while it remains set, so cancellation can retry its
    // own FAILED slot without allowing another active owner to take it over.
    std::atomic<bool> failure_propagation_pending{false};

    // Only the Scheduler attaches consumers and releases their credits.
    std::vector<TaskSlot> fanout_consumers;
    // Only the next Group on the same chips can wait
    // for this producer to enter dispatch rather than complete.
    TaskSlot dispatch_consumer{INVALID_SLOT};
    int32_t fanout_total{0};                  // scope ref + retained consumer refs
    std::atomic<int32_t> fanout_released{0};  // incremented as each ref is released

    // Failed writers keep their TensorMap journal through the last registration.
    std::vector<TensorKey> output_keys;

    // --- Producer tasks this task depends on (for deferred release) ---
    // When this task reaches COMPLETED, the Scheduler releases one fanout ref
    // on each producer — mirroring L2's "deferred release: walk fanin" step.
    std::vector<TaskSlot> fanin_producers;

    // --- Failure state ---
    // Root worker failures and downstream poison both land here. The
    // originating RunState owns first-error-wins reporting.
    //
    std::string failure_message;
    // Runtime-owned OUTPUT slabs live in the Worker's HeapRing and are
    // reclaimed implicitly by Ring::release(slot) — no per-slot
    // munmap is needed. See docs/orchestrator.md §8b.

    // --- HeapRing layer membership (Strict-1 per-scope rings) ---
    // Set by Ring::alloc from the caller's scope depth. ring_idx picks
    // which of the MAX_RING_DEPTH heaps holds this slot's slab;
    // Only slots with an actual slab have a nonnegative FIFO position.
    int32_t ring_idx{0};
    int32_t ring_slot_idx{0};

    // --- Group bookkeeping ---
    std::mutex group_mu;
    std::vector<GroupMemberState> group_member_states;
    std::vector<EndpointOutcome> group_member_outcomes;
    std::atomic<int32_t> group_terminal_count{0};
    // Direct MPI members share a Host staging barrier.
    // The group slot outlives every member's terminal event.
    std::atomic<int32_t> pending_host_prepares{0};
    size_t retained_stage_bytes{0};
    std::atomic<bool> group_failed{false};
    int32_t group_first_failure_index{-1};
    std::string group_first_failure_message;

    // Writers hold group_mu. A failed publication can precede the endpoint's terminal event.
    void record_group_failure_locked(int32_t index, std::string message) noexcept {
        if (group_failed.load(std::memory_order_relaxed)) return;
        group_first_failure_index = index;
        group_first_failure_message.swap(message);
        group_failed.store(true, std::memory_order_release);
    }

    bool is_group() const { return is_group_; }
    int32_t group_size() const {
        if (!is_group_) return 1;
        return static_cast<int32_t>(task_args_list.empty() ? target_worker_ids.size() : task_args_list.size());
    }
    const RemoteTaskArgsSidecar &remote_sidecar_for(int32_t i) const {
        static const RemoteTaskArgsSidecar empty;
        if (is_group_) {
            if (i < 0 || static_cast<size_t>(i) >= remote_sidecars.size()) return empty;
            return remote_sidecars[static_cast<size_t>(i)];
        }
        return remote_sidecar;
    }

    // Explicit arguments only. Shared templates are decoded by the CHIP child.
    // `i` must be 0 for non-group slots; 0..group_size()-1 for groups.
    const TaskArgs &args(int32_t i) const { return is_group_ ? task_args_list.at(static_cast<size_t>(i)) : task_args; }

    TaskSlotState() = default;
    TaskSlotState(const TaskSlotState &) = delete;
    TaskSlotState &operator=(const TaskSlotState &) = delete;

    void reset();
};

// The one claim every failure path uses to move a task to FAILED: a device
// completion poisoning its consumers, a run cancellation, and a submit that
// wires onto a producer that has already failed. Returns the state the slot
// held when the claim was won, or std::nullopt when the slot was not claimable
// — already terminal, or RUNNING and therefore owned by the device until its
// own completion arrives.
//
// The Scheduler serializes claims with registration and completion.
// BUILDING retains retryable release debt if registration threw.
std::optional<TaskState> claim_task_failure(TaskSlotState &s, const std::string &message);

// Settle a fully prepared propagation debt and claim its reference releases.
// Callers finish every fallible local snapshot first. Only BUILDING handoff and
// cancellation-owned claims use debt, so no active propagation contender may
// be preparing the same slot concurrently.
bool commit_failure_propagation(TaskSlotState &s) noexcept;

// Records every not-yet-terminal member of a group slot as SKIPPED. A no-op on
// a single-task slot. Called by whoever owns a failure's propagation, so a
// group that never dispatched still reports one terminal outcome per member.
void mark_group_members_skipped(TaskSlotState &s, const std::string &message);

// Only the final live producer queues a pending consumer.
bool try_mark_ready(TaskSlotState &s);

// =============================================================================
// ReadyQueue — Scheduler dispatches registered tasks
// =============================================================================

class ReadyQueue {
public:
    void push(TaskSlot slot);
    void push(RunId run_id, TaskSlot slot);

    // Non-blocking: returns false immediately if empty.
    bool try_pop(TaskSlot &out);
    bool try_pop(RunId run_id, TaskSlot &out);
    bool pop_if_front(std::optional<RunId> run, TaskSlot expected);

    bool empty() const;
    bool empty(RunId run_id) const;

    // Non-blocking: copies the front without removing it.
    bool try_front(TaskSlot &out);
    bool try_front(RunId run_id, TaskSlot &out);

    void erase_run(RunId run_id);

private:
    std::unordered_map<RunId, std::queue<TaskSlot>> queues_;
    std::deque<RunId> run_order_;
    mutable std::mutex mu_;
};

// Directed NEXT_LEVEL queues. Worker registration is complete before reset()
// and the worker-id mapping is immutable while scheduling is active.
class NextLevelReadyQueues {
public:
    void reset(const std::vector<int32_t> &worker_ids);
    void push_single(int32_t worker_id, TaskSlot slot);
    void push_single(int32_t worker_id, RunId run_id, TaskSlot slot);
    bool try_pop_single(int32_t worker_id, TaskSlot &out);
    bool try_pop_single(int32_t worker_id, RunId run_id, TaskSlot &out);
    bool pop_single_if_front(int32_t worker_id, std::optional<RunId> run, TaskSlot expected);
    bool pop_group_if_front(std::optional<RunId> run, TaskSlot expected) {
        return group_queue_.pop_if_front(run, expected);
    }
    bool try_front_single(int32_t worker_id, TaskSlot &out);
    bool try_front_single(int32_t worker_id, RunId run_id, TaskSlot &out);
    void push_group(TaskSlot slot);
    void push_group(RunId run_id, TaskSlot slot);
    bool try_front_group(TaskSlot &out);
    bool try_front_group(RunId run_id, TaskSlot &out);
    bool try_pop_group(TaskSlot &out);
    bool try_pop_group(RunId run_id, TaskSlot &out);
    bool groups_empty() const;
    bool groups_empty(RunId run_id) const;
    bool single_empty(int32_t worker_id, RunId run_id) const;
    bool singles_empty(RunId run_id) const;
    void erase_run(RunId run_id);
    const std::vector<int32_t> &worker_ids() const { return worker_ids_; }

private:
    size_t index_for(int32_t worker_id) const;

    std::vector<int32_t> worker_ids_;
    std::vector<std::unique_ptr<ReadyQueue>> queues_;
    ReadyQueue group_queue_;
};

class DirectedSubReadyQueues {
public:
    void push_single(int32_t worker_id, RunId run_id, TaskSlot slot);
    bool try_front_single(int32_t worker_id, std::optional<RunId> run_id, TaskSlot &out);
    bool pop_single_if_front(int32_t worker_id, std::optional<RunId> run_id, TaskSlot expected);
    std::vector<int32_t> pending_worker_ids() const;
    void erase_run(RunId run_id);

private:
    mutable std::mutex mutex_;
    std::map<int32_t, ReadyQueue> pending_;
};
