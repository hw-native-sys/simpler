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
 * Worker — top-level distributed worker node.
 *
 * Worker is the implementation of one level in the hierarchy (L3, L4, …).
 * It contains the full scheduling engine (TensorMap, Allocator, Scope,
 * Orchestrator, Scheduler) and a set of sub-workers (each a forked Python
 * child reachable via a shared-memory mailbox) it dispatches to.
 *
 * Public surface:
 *   - add_worker(type, mailbox)    — register a sub-worker (before init).
 *                                    `mailbox` is a MAP_SHARED region whose
 *                                    byte extent the caller passes with it;
 *                                    the real worker
 *                                    (a `ChipWorker` for NEXT_LEVEL, a
 *                                    Python callable for SUB) lives in
 *                                    the forked child.
 *   - init() / close()             — lifecycle
 *   - get_orchestrator()           — accessor used by the Python facade
 *                                    (scope_begin / drain / scope_end live
 *                                     on the Orchestrator, not here)
 *
 * Worker holds no submit / scope / drain / active-task bookkeeping — those
 * concepts belong to Orchestrator.
 *
 * Construction is separated from `init()` so Python callers can mmap the
 * HeapRing in the parent process *before* forking children (children see the
 * MAP_SHARED region at the same virtual address). Start the scheduler and
 * WorkerThreads with `init()` only after forks have happened.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "ring.h"
#include "orchestrator.h"
#include "scheduler.h"
#include "scope.h"
#include "tensormap.h"
#include "types.h"
#include "worker_manager.h"

// Only reported after native shutdown succeeds. Child reaping can continue.
class RunRetirementError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class Worker {
public:
    // Construct a Worker for hierarchy `level`. `heap_ring_size` is the
    // MAP_SHARED|MAP_ANONYMOUS region handed out by the Orchestrator for
    // auto-allocated OUTPUT tensors and `orch.alloc()` buffers.
    //
    // The heap is mmap'd here (before any fork) so forked child workers
    // inherit the same mapping. Thread-hostile hygiene (setenv of
    // OMP/MKL/BLIS/OPENBLAS thread-count knobs and the pthread_atfork
    // installation) also runs in the ctor, still in the parent, before
    // child forks.
    explicit Worker(int32_t level, uint64_t heap_ring_size = DEFAULT_HEAP_RING_SIZE);
    Worker(int32_t level, uint64_t heap_ring_size, const std::vector<int> &heap_fds);
    std::vector<int> shared_heap_fds() const { return allocator_.shared_fds(); }
    ~Worker();

    // The native mapping remains valid through endpoint and scheduler teardown,
    // independently of the caller's descriptor and Python mapping lifetime.
    void *map_mailbox(int fd, size_t bytes);

    Worker(const Worker &) = delete;
    Worker &operator=(const Worker &) = delete;

    // Register a sub-worker before calling init(). `mailbox` is a MAP_SHARED
    // region of `mailbox_bytes` bytes, which must hold the
    // `layout.size_for_grant(granted_sets)` the grant implies — an undersized
    // registration is refused here rather than when the endpoint writes its
    // entry table. The real worker (a `ChipWorker` for NEXT_LEVEL, a Python
    // callable for SUB) lives in the forked child and consumes the mailbox via
    // the Python child loop.
    // `child_pid` is the forked child servicing `mailbox`, or -1 when the
    // caller owns no waitable child.
    void add_worker(
        WorkerType type, void *mailbox, size_t mailbox_bytes, int child_pid = -1, uint32_t granted_sets = 1,
        bool local_chip = false, MailboxLayout layout = {}
    );
    void add_next_level_worker(
        int32_t worker_id, void *mailbox, size_t mailbox_bytes, int child_pid = -1, uint32_t granted_sets = 1,
        bool local_chip = false
    );

    void add_remote_l3_mpi(
        int32_t worker_id, uint64_t session_id, const std::string &transport_name,
        const std::shared_ptr<class MpiDirectTransportHub> &hub, double attach_timeout_s, double runtime_timeout_s,
        int32_t remote_worker_level = 3, bool stage_l3_host_buffers = false, bool stage_l2_host_none = false,
        bool local_host = false
    );

    void set_transport_progress(std::shared_ptr<SchedulerTransportProgress> progress);

    // Start the scheduler thread. Must be called AFTER the parent has forked
    // any child workers — init() spins up threads in the parent that would
    // otherwise be accidentally inherited across fork.
    void init();

    void configure_pipeline_depth(uint32_t granted_sets) {
        if (initialized_) throw std::logic_error("Worker: configure_pipeline_depth after init");
        orchestrator_.configure_pipeline_depth(granted_sets);
    }

    // Stop new dispatches while keeping child control endpoints available for terminal recovery.
    void stop_dispatch_for_close() { scheduler_.stop_dispatch_for_close(); }

    // Shut down the Scheduler thread and release resources.
    void close();

    // Accessor: the Orchestrator handle used by the user's orch fn. Valid
    // only between init() and close().
    Orchestrator &get_orchestrator() { return orchestrator_; }

    // Forward CTRL_PREPARE to a specific NEXT_LEVEL worker (prewarm path
    // used by the Python facade at end of _start_hierarchical).
    void control_prepare(int worker_id, const uint8_t *digest) { manager_.control_prepare(worker_id, digest); }

    // Drive a single chip child through one CommDomain alloc / release.  The
    // Python orch facade is expected to call this on every participating chip
    // in parallel (one thread per chip) so the child-side `file_barrier` can
    // converge.  Blocks per-chip until CONTROL_DONE; raises on child error.
    void control_alloc_domain(int worker_id, const std::string &request_shm_name, const std::string &reply_shm_name) {
        manager_.control_alloc_domain(worker_id, request_shm_name.c_str(), reply_shm_name.c_str());
    }
    void control_release_domain(int worker_id, const std::string &request_shm_name) {
        manager_.control_release_domain(worker_id, request_shm_name.c_str());
    }
    void control_comm_init(int worker_id, const std::string &request_shm_name) {
        manager_.control_comm_init(worker_id, request_shm_name.c_str());
    }

    ControlResult
    control_digest_only(WorkerType type, int worker_id, uint64_t sub_cmd, const uint8_t *digest, double timeout_s) {
        return manager_.control_digest_only(type, worker_id, sub_cmd, digest, timeout_s);
    }
    std::vector<uint8_t> control_payload(
        WorkerType type, int worker_id, uint64_t sub_cmd, const void *payload, size_t payload_size, double timeout_s,
        bool retiring = false
    ) {
        return manager_.control_payload(type, worker_id, sub_cmd, payload, payload_size, timeout_s, retiring);
    }
    void check_control_payloads_retired() { manager_.check_control_payloads_retired(); }
    ControlResult remote_prepare_register(
        int worker_id, remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind, const void *payload,
        size_t payload_size, const uint8_t *digest
    ) {
        return manager_.control_remote_prepare_register(
            worker_id, target_registry, callable_kind, payload, payload_size, digest
        );
    }
    ControlResult remote_commit_register(
        int worker_id, remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind,
        const uint8_t *digest
    ) {
        return manager_.control_remote_commit_register(worker_id, target_registry, callable_kind, digest);
    }
    ControlResult remote_abort_register(
        int worker_id, remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind,
        const uint8_t *digest
    ) {
        return manager_.control_remote_abort_register(worker_id, target_registry, callable_kind, digest);
    }
    ControlResult remote_unregister(
        int worker_id, remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind,
        const uint8_t *digest
    ) {
        return manager_.control_remote_unregister(worker_id, target_registry, callable_kind, digest);
    }
    RemoteBufferHandle remote_malloc(int worker_id, size_t size) {
        return manager_.control_remote_malloc(worker_id, size);
    }
    void remote_free(const RemoteBufferHandle &handle) { manager_.control_remote_free(handle); }
    void remote_copy_to(const RemoteBufferHandle &handle, uint64_t offset, const void *src, size_t size) {
        manager_.control_remote_copy_to(handle, offset, src, size);
    }
    void remote_copy_from(void *dst, const RemoteBufferHandle &handle, uint64_t offset, size_t size) {
        manager_.control_remote_copy_from(dst, handle, offset, size);
    }
    RemoteBufferExport remote_export(
        const RemoteBufferHandle &handle, uint64_t offset, uint64_t size, uint32_t access_flags,
        const std::string &transport_profile
    ) {
        return manager_.control_remote_export(handle, offset, size, access_flags, transport_profile);
    }
    RemoteBufferHandle
    remote_import(int32_t importer_worker_id, const RemoteBufferExport &export_desc, uint32_t requested_access_flags) {
        return manager_.control_remote_import(importer_worker_id, export_desc, requested_access_flags);
    }
    void remote_release_import(const RemoteBufferHandle &handle) { manager_.control_remote_release_import(handle); }
    std::vector<uint8_t> remote_domain_control(
        int worker_id, remote_l3::ControlName control_name, const std::vector<uint8_t> &command_bytes
    ) {
        return manager_.control_remote_domain(worker_id, control_name, command_bytes);
    }

    bool import_copy_host_fd(
        int worker_id, int socket, int fd, const CanonicalIdentity &identity, uint64_t size, uint8_t access,
        bool allow_import
    ) {
        auto *target = manager_.get_worker_by_id(WorkerType::NEXT_LEVEL, worker_id);
        if (!target) throw std::invalid_argument("unknown Host FD target");
        return target->control_import_host_fd({socket, fd, identity, size, access, allow_import});
    }

    void set_sub_host_socket(int worker_id, int fd) {
        auto *target = manager_.get_worker_by_id(WorkerType::SUB, worker_id);
        if (!target) throw std::invalid_argument("unknown SubWorker");
        target->set_sub_host_socket(fd);
    }

    bool
    local_host_control(int worker_id, remote_l3::ControlName name, const std::vector<uint8_t> &data, bool sub = false) {
        if (sub) {
            auto *target = manager_.get_worker_by_id(WorkerType::SUB, worker_id);
            if (!target || !target->caps().local_host ||
                (name != remote_l3::ControlName::CONNECT_HOST_FD && name != remote_l3::ControlName::RELEASE_HOST_FD))
                throw std::invalid_argument("expected a local MPI SubWorker connection");
            const auto reply = target->control_remote_domain(name, data);
            if (reply.empty()) return true;
            if (name == remote_l3::ControlName::CONNECT_HOST_FD && reply.size() == 1 && reply[0] == 1) return false;
            throw std::runtime_error("unexpected SubWorker FD connection reply");
        }
        auto *target = manager_.get_worker_by_id(WorkerType::NEXT_LEVEL, worker_id);
        if (!target || !target->caps().local_host || !target->caps().supports_host_stage_barrier ||
            (name != remote_l3::ControlName::CONNECT_HOST_FD && name != remote_l3::ControlName::IMPORT_HOST_FD &&
             name != remote_l3::ControlName::RELEASE_HOST_FD))
            throw std::invalid_argument("local Host control requires a same-host Direct MPI endpoint");
        target->control_remote_domain(name, data);
        return true;
    }

    std::vector<uint8_t> remote_l2_memory_control(
        int worker_id, remote_l3::ControlName control_name, const std::vector<uint8_t> &command_bytes
    ) {
        return manager_.control_remote_l2_memory(worker_id, control_name, command_bytes);
    }

    // Device memory on a next-level worker. The Worker is the sole owner of buffer lifecycle; the
    // Python Orchestrator's malloc/free/copy are thin wrappers that route back here. Each resolves
    // the target worker thread and forwards to its control-plane op (CTRL_MALLOC / FREE / COPY).
    uint64_t malloc(int worker_id, size_t size) {
        auto *wt = manager_.get_worker_by_id(WorkerType::NEXT_LEVEL, worker_id);
        if (!wt) throw std::runtime_error("Worker::malloc: invalid worker_id");
        return wt->control_malloc(size);
    }
    void free(int worker_id, uint64_t ptr) {
        auto *wt = manager_.get_worker_by_id(WorkerType::NEXT_LEVEL, worker_id);
        if (!wt) throw std::runtime_error("Worker::free: invalid worker_id");
        wt->control_free(ptr);
    }
    // Both ends of a copy are handles: the child resolves each descriptor through its
    // ImportRegistry, so neither side is described by an address the parent minted. `span` says
    // which byte range of each backing the copy covers, so a partial update names the whole
    // allocation and an offset into it rather than an address part-way in.
    void copy_to(int worker_id, const BufferDescriptor &dst, const BufferDescriptor &src, const CopySpan &span) {
        auto *wt = manager_.get_worker_by_id(WorkerType::NEXT_LEVEL, worker_id);
        if (!wt) throw std::runtime_error("Worker::copy_to: invalid worker_id");
        wt->control_copy_to(dst, src, span);
    }
    void copy_from(int worker_id, const BufferDescriptor &dst, const BufferDescriptor &src, const CopySpan &span) {
        auto *wt = manager_.get_worker_by_id(WorkerType::NEXT_LEVEL, worker_id);
        if (!wt) throw std::runtime_error("Worker::copy_from: invalid worker_id");
        wt->control_copy_from(dst, src, span);
    }

    // Broadcast CTRL_REGISTER / CTRL_UNREGISTER for a ChipCallable digest to
    // every NEXT_LEVEL child in parallel. `blob_ptr`/`blob_size` describe
    // the contiguous ChipCallable bytes (see PyChipCallable::buffer_ptr /
    // buffer_size). Register returns per-child status so the facade can
    // reverse only confirmed installs; unregister remains best-effort.
    std::vector<ControlResult> broadcast_register_all(uint64_t blob_ptr, uint64_t blob_size, const uint8_t *digest) {
        return manager_.broadcast_register_all(
            reinterpret_cast<const void *>(blob_ptr), static_cast<size_t>(blob_size), digest
        );
    }
    std::vector<std::string> broadcast_unregister_all(const uint8_t *digest) {
        return manager_.broadcast_unregister_all(digest);
    }
    std::vector<ControlResult> broadcast_control_all(
        WorkerType type, uint64_t sub_cmd, const void *payload, size_t payload_size, const uint8_t *digest,
        double timeout_s, const std::vector<int32_t> &selected = {}
    ) {
        return manager_.broadcast_control_all(type, sub_cmd, payload, payload_size, digest, timeout_s, selected);
    }

private:
    void shutdown();

    int32_t level_;
    bool initialized_{false};

    struct MailboxMapping;
    // Destroyed after every component that can access a mailbox.
    std::vector<std::unique_ptr<MailboxMapping>> mailbox_mappings_;

    // --- Scheduling engine components ---
    // Per-task slot state lives inside `allocator_` (Ring) — Orchestrator
    // and Scheduler access it via `allocator_.slot_state(id)`. The slot
    // itself is the dispatch state; no separate fixed-size slots array.
    TensorMap tensormap_;
    Ring allocator_;
    Scope scope_;
    // NEXT_LEVEL singles use one FIFO per stable worker id; groups use one
    // FIFO whose head launches only when every requested worker is idle.
    NextLevelReadyQueues ready_next_level_queues_;
    ReadyQueue ready_sub_queue_;
    DirectedSubReadyQueues targeted_sub_queues_;
    Orchestrator orchestrator_{level_};
    std::shared_ptr<SchedulerTransportProgress> transport_progress_;
    Scheduler scheduler_;
    WorkerManager manager_{&orchestrator_.group_pool()};
};
