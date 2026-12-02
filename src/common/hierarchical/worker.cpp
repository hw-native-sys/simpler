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

#include "worker.h"

#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <utility>

#include "remote_endpoint.h"
#include "mpi_direct_transport.h"

// ---------------------------------------------------------------------------
namespace {

// Appends into a NUL-terminated buffer, truncating rather than overflowing.
// snprintf reports the length it wanted, not the length it wrote, so a
// would-be-longer result saturates `len` at the last writable index. With no
// format arguments, `fmt` is appended as text rather than interpreted.
template <typename... Args>
size_t append_truncating(char *buf, size_t cap, size_t len, const char *fmt, Args... args) {
    if (len + 1 >= cap) return cap - 1;
    int wanted;
    if constexpr (sizeof...(Args) == 0) {
        // No arguments to consume, so `fmt` is text, not a format string;
        // forwarding it as one is the non-literal, argument-free shape that
        // -Wformat-security rejects.
        wanted = std::snprintf(buf + len, cap - len, "%s", fmt);
    } else {
        wanted = std::snprintf(buf + len, cap - len, fmt, args...);
    }
    if (wanted < 0) return len;
    return static_cast<size_t>(wanted) >= cap - len ? cap - 1 : len + static_cast<size_t>(wanted);
}

void report_reservation_stall(void *, const Scheduler::ReservationStallDiagnostic &diagnostic) noexcept {
    // Formatted into automatic storage and emitted with one write(2): the sink
    // is noexcept and runs on the scheduler dispatch path, so it allocates
    // nothing (a throwing allocation here would terminate the process), takes
    // avoids a stdio lock on the scheduler thread and leaves
    // nothing running for process exit to race. A message longer than the
    // buffer loses its tail, which for a diagnostic beats any of those.
    char message[512];
    size_t len = append_truncating(
        message, sizeof(message), 0, "[WARN] NEXT_LEVEL group reservation stalled: group_slot=%d busy_target_ids=[",
        diagnostic.group_slot
    );
    for (size_t i = 0; i < diagnostic.busy_target_count; ++i) {
        len = append_truncating(
            message, sizeof(message), len, "%s%d", i == 0 ? "" : ",", diagnostic.busy_target_worker_ids[i]
        );
    }
    len = append_truncating(message, sizeof(message), len, "] idle_targets_with_queued_singles=[");
    for (size_t i = 0; i < diagnostic.idle_queued_target_count; ++i) {
        len = append_truncating(
            message, sizeof(message), len, "%s%d:head_slot=%d", i == 0 ? "" : ",",
            diagnostic.idle_queued_target_worker_ids[i], diagnostic.idle_queued_single_head_slots[i]
        );
    }
    len = append_truncating(message, sizeof(message), len, "]\n");
    // A truncated tail still has to end the line, or this diagnostic runs into
    // whatever writes to stderr next.
    if (len > 0 && message[len - 1] != '\n') message[len - 1] = '\n';
    ssize_t written = ::write(STDERR_FILENO, message, len);
    (void)written;
}

}  // namespace

// ---------------------------------------------------------------------------
// Worker
// ---------------------------------------------------------------------------

Worker::Worker(int32_t level, uint64_t heap_ring_size) :
    Worker(level, heap_ring_size, {}) {}

Worker::Worker(
    int32_t level, uint64_t heap_ring_size, const std::vector<int> &heap_fds, const std::vector<std::string> &heap_names
) :
    level_(level) {
    allocator_.init_shared(heap_ring_size, heap_fds, ALLOC_TIMEOUT_MS, heap_names);
}

Worker::~Worker() {
    if (initialized_) close();
}

remote_l3::HelloPayload Worker::add_remote_l3_mpi(
    int32_t worker_id, uint64_t session_id, const std::string &transport_name,
    const std::shared_ptr<MpiDirectTransportHub> &hub, double attach_timeout_s, double runtime_timeout_s,
    int32_t remote_worker_level
) {
    if (initialized_) throw std::runtime_error("Worker: add_remote_l3_mpi after init");
    if (remote_worker_level != 2 && remote_worker_level != 3) {
        throw std::invalid_argument("MPI executor must be an L2 or L3 worker");
    }
    const auto kind = remote_worker_level == 2 ? WorkerEndpointKind::REMOTE_L2 : WorkerEndpointKind::REMOTE_L3;
    auto transport = std::make_unique<MpiDirectTransport>(hub, worker_id, attach_timeout_s, runtime_timeout_s);
    auto hello = transport->expect_hello_ready(remote_worker_level == 2);
    manager_.add_next_level_endpoint(
        std::make_unique<RemoteL3Endpoint>(
            worker_id, session_id, transport_name, std::move(transport), kind, hello.resource_sets, hello.process_id
        )
    );
    return hello;
}

void Worker::add_mpi_sub_worker(
    int32_t worker_id, uint64_t session_id, const std::shared_ptr<MpiDirectTransportHub> &hub, double startup_timeout_s,
    double runtime_timeout_s
) {
    if (initialized_) throw std::runtime_error("Worker: add_mpi_sub_worker after init");
    if (worker_id < 0 || worker_id >= remote_l3::SUB_ROUTE_BIT)
        throw std::invalid_argument("SUB worker id outside its namespace");
    auto transport = std::make_unique<MpiDirectTransport>(
        hub, remote_l3::SUB_ROUTE_BIT | worker_id, startup_timeout_s, runtime_timeout_s
    );
    transport->expect_hello_ready(false, true);
    manager_.add_sub_endpoint(
        std::make_unique<RemoteL3Endpoint>(
            worker_id, session_id, "mpi", std::move(transport), WorkerEndpointKind::REMOTE_SUB
        )
    );
}

void Worker::init() {
    if (initialized_) throw std::runtime_error("Worker: already initialized");

    // Start WorkerManager first — creates endpoint lanes.
    // The on_complete callback routes through the Scheduler's worker_done().
    manager_.start(
        &allocator_,
        [this](WorkerCompletion completion) {
            // Terminal-only host/remote endpoints retain their existing quiesced
            // completion fallback. Local device ENDED arrives earlier, separately.
            // A terminal-only endpoint also returns physical credit here.
            // Its new capacity bounds the leases that retirement may wake.
            orchestrator_.note_endpoint_capacity(completion.worker_id, completion.admissible_run_resource_sets);
            orchestrator_.mark_task_ended(completion.task_slot, completion.group_index);
            scheduler_.worker_done(std::move(completion));
        },
        [this](WorkerDispatch dispatch) {
            orchestrator_.mark_task_accepted(dispatch.task_slot);
        },
        [this](WorkerDispatch dispatch) {
            TaskSlotState *slot = allocator_.slot_state(dispatch.task_slot);
            if (slot != nullptr) orchestrator_.notify_run_staged(slot->run_id);
        },
        [this](WorkerCompletion ended) {
            orchestrator_.note_endpoint_capacity(ended.worker_id, ended.admissible_run_resource_sets);
            orchestrator_.mark_task_ended(ended.task_slot, ended.group_index);
        },
        [this](RunId run_id) noexcept {
            return orchestrator_.run_observation_requested(run_id);
        },
        [this](RunId run_id) noexcept {
            return orchestrator_.run_activation_authorized(run_id);
        }
    );
    ready_next_level_queues_.reset(manager_.next_level_worker_ids());
    orchestrator_.init(
        &tensormap_, &allocator_, &scope_, &ready_sub_queue_, &ready_next_level_queues_, &manager_, [this] {
            scheduler_.notify_ready();
        }
    );

    Scheduler::Config cfg;
    cfg.ring = &allocator_;
    cfg.ready_sub_queue = &ready_sub_queue_;
    cfg.ready_next_level_queues = &ready_next_level_queues_;
    cfg.manager = &manager_;
    cfg.enqueue_ready_cb = [this](TaskSlot slot) {
        orchestrator_.enqueue_ready(slot);
    };
    cfg.active_run_cb = [this] {
        return orchestrator_.dispatchable_run_id();
    };
    cfg.preparable_run_cb = [this] {
        return orchestrator_.preparable_run_id();
    };
    cfg.preparable_runs_cb = [this] {
        return orchestrator_.preparable_run_ids();
    };
    cfg.can_stage_run_on_worker_cb = [this](RunId run_id, int32_t worker_id) {
        return orchestrator_.can_stage_run_on_worker(run_id, worker_id);
    };
    cfg.early_launch_run_cb = [this] {
        return orchestrator_.early_launch_run_id();
    };
    cfg.early_launch_runs_cb = [this] {
        return orchestrator_.early_launch_run_ids();
    };
    cfg.on_consumed_cb = [this](TaskSlot slot) {
        orchestrator_.on_consumed(slot);
    };
    cfg.note_endpoint_capacity_cb = [this](int32_t worker_id, uint32_t sets) {
        orchestrator_.note_endpoint_capacity(worker_id, sets);
    };
    cfg.on_task_failed_cb = [this](TaskSlot slot, const std::string &message) {
        orchestrator_.report_task_error(slot, message);
    };
    cfg.reservation_stall_sink = report_reservation_stall;

    scheduler_.start(cfg);
    // Allocator compaction and scheduler slot access share this mutex.
    orchestrator_.set_scheduler_loop_mutex(&scheduler_.loop_mutex());
    initialized_ = true;
}

void Worker::close() {
    if (!initialized_) return;
    scheduler_.request_stop();
    scheduler_.stop();
    manager_.stop();
    allocator_.shutdown();
    initialized_ = false;
}
