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
 * Orchestrator, Scheduler) and dispatches to child MPI ranks.
 * Register NEXT_LEVEL and SUB routes before initialization.
 *   - init() / close()             — lifecycle
 *   - get_orchestrator()           — accessor used by the Python facade
 *                                    (scope_begin / drain / scope_end live
 *                                     on the Orchestrator, not here)
 *
 * Worker holds no submit / scope / drain / active-task bookkeeping — those
 * concepts belong to Orchestrator.
 *
 * Construction maps the heap rings. Register the endpoints for this rank
 * before `init()` starts the scheduler and WorkerThreads.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ring.h"
#include "orchestrator.h"
#include "scheduler.h"
#include "scope.h"
#include "tensormap.h"
#include "types.h"
#include "worker_manager.h"

class Worker {
public:
    // Map the intermediate storage used by auto-allocated outputs and orch.alloc().
    // Named heap fds let colocated ranks import slices with the same canonical identity.
    explicit Worker(int32_t level, uint64_t heap_ring_size = DEFAULT_HEAP_RING_SIZE);
    Worker(
        int32_t level, uint64_t heap_ring_size, const std::vector<int> &heap_fds,
        const std::vector<std::string> &heap_names = {}
    );
    std::vector<int> shared_heap_fds() const { return allocator_.shared_fds(); }
    ~Worker();

    Worker(const Worker &) = delete;
    Worker &operator=(const Worker &) = delete;

    // Register a REMOTE_L3 endpoint only after its session runner completed
    // prestart and reported HELLO READY on the command lane.
    remote_l3::HelloPayload add_remote_l3_mpi(
        int32_t worker_id, uint64_t session_id, const std::string &transport_name,
        const std::shared_ptr<class MpiDirectTransportHub> &hub, double attach_timeout_s, double runtime_timeout_s,
        int32_t remote_worker_level = 3
    );

    void add_mpi_sub_worker(
        int32_t worker_id, uint64_t session_id, const std::shared_ptr<MpiDirectTransportHub> &hub,
        double startup_timeout_s, double runtime_timeout_s
    );
    void control_sub(int32_t worker_id, remote_l3::ControlName control, const std::vector<uint8_t> &payload) {
        manager_.control_sub(worker_id, control, payload);
    }

    // Start the scheduler after the MPI endpoints have completed their handshake.
    void init();

    void configure_pipeline_depth(
        uint32_t depth, uint32_t pending_depth = 0, uint32_t launch_depth = 1, uint32_t initial_admission_depth = 0
    ) {
        if (initialized_) throw std::logic_error("Worker: configure_pipeline_depth after init");
        orchestrator_.configure_pipeline_depth(depth, pending_depth, launch_depth, initial_admission_depth);
    }

    // Shut down the Scheduler thread and release resources.
    void close();

    // Accessor: the Orchestrator handle used by the user's orch fn. Valid
    // only between init() and close().
    Orchestrator &get_orchestrator() { return orchestrator_; }

    // Forward CTRL_PREPARE to a specific NEXT_LEVEL worker (prewarm path
    // used by the Python facade at end of _start_hierarchical).
    void control_prepare(int worker_id, const uint8_t *digest) { manager_.control_prepare(worker_id, digest); }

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
    std::vector<uint8_t> remote_resource_control(
        int worker_id, remote_l3::ControlName control_name, const std::vector<uint8_t> &command_bytes
    ) {
        return manager_.control_remote_resource(worker_id, control_name, command_bytes);
    }

    MpiChipSnapshot chip_snapshot(int32_t worker_id) {
        auto *worker = manager_.get_worker_by_id(WorkerType::NEXT_LEVEL, worker_id);
        if (!worker) throw std::out_of_range("unknown chip endpoint");
        return worker->chip_snapshot();
    }

private:
    int32_t level_;
    bool initialized_{false};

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
    Orchestrator orchestrator_;
    Scheduler scheduler_;
    WorkerManager manager_;
};
