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
// Fork hygiene
// ---------------------------------------------------------------------------
//
// Thread-pool libraries linked transitively into the Python process (OpenMP,
// OpenBLAS, MKL, BLIS, KMP) spin up worker threads on first use, and those
// threads do not survive `fork()` cleanly. Pin each library to a single
// thread before Worker children are forked, and let KMP tolerate duplicate
// libomp loads on macOS where multiple shared libraries link against their
// own copy.

namespace {

std::once_flag g_fork_hygiene_once;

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
    // no stdio lock a forked Worker child could inherit held, and leaves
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

void apply_env_defaults_once() {
    // setenv with overwrite=0 leaves user-supplied values intact.
    setenv("OMP_NUM_THREADS", "1", 0);
    setenv("OPENBLAS_NUM_THREADS", "1", 0);
    setenv("MKL_NUM_THREADS", "1", 0);
    setenv("BLIS_NUM_THREADS", "1", 0);
#if defined(__APPLE__)
    setenv("KMP_DUPLICATE_LIB_OK", "TRUE", 0);
#endif
}

void fork_hygiene_once() { std::call_once(g_fork_hygiene_once, apply_env_defaults_once); }

}  // namespace

// ---------------------------------------------------------------------------
// Worker
// ---------------------------------------------------------------------------

struct Worker::MailboxMapping {
    void *address;
    size_t bytes;

    MailboxMapping(int fd, size_t extent) :
        address(MAP_FAILED),
        bytes(extent) {
        struct stat backing{};
        if (fstat(fd, &backing) != 0) throw std::system_error(errno, std::generic_category(), "Worker mailbox fstat");
        if (bytes == 0 || backing.st_size < 0 || bytes > static_cast<uint64_t>(backing.st_size))
            throw std::invalid_argument("Worker mailbox extent exceeds its shared backing or is empty");
        address = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (address == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "Worker mailbox mmap");
    }

    ~MailboxMapping() { munmap(address, bytes); }
    MailboxMapping(const MailboxMapping &) = delete;
    MailboxMapping &operator=(const MailboxMapping &) = delete;
};

Worker::Worker(int32_t level, uint64_t heap_ring_size) :
    Worker(level, heap_ring_size, {}) {}

Worker::Worker(int32_t level, uint64_t heap_ring_size, const std::vector<int> &heap_fds) :
    level_(level) {
    // Fork hygiene runs before the HeapRing mmap so the env-var defaults
    // apply to any thread-pool library that observes them at library init.
    fork_hygiene_once();

    // mmap the HeapRing region here, in the ctor, so Python callers can
    // construct the Worker before fork()-ing children. The children
    // inherit the MAP_SHARED region at the same virtual address.
    allocator_.init_shared(heap_ring_size, heap_fds, ALLOC_TIMEOUT_MS);
}

void *Worker::map_mailbox(int fd, size_t bytes) {
    if (initialized_) throw std::runtime_error("Worker: map_mailbox after init");
    auto mapping = std::make_unique<MailboxMapping>(fd, bytes);
    void *address = mapping->address;
    mailbox_mappings_.push_back(std::move(mapping));
    return address;
}

Worker::~Worker() {
    if (initialized_) close();
}

void Worker::add_worker(
    WorkerType type, void *mailbox, size_t mailbox_bytes, int child_pid, uint32_t granted_sets,
    bool supports_cohort_prepare
) {
    if (initialized_) throw std::runtime_error("Worker: add_worker after init");
    if (type == WorkerType::NEXT_LEVEL) {
        manager_.add_next_level(mailbox, mailbox_bytes, child_pid, granted_sets, supports_cohort_prepare);
    } else manager_.add_sub(mailbox, mailbox_bytes, child_pid);
}

void Worker::add_next_level_worker(
    int32_t worker_id, void *mailbox, size_t mailbox_bytes, int child_pid, uint32_t granted_sets,
    bool supports_cohort_prepare
) {
    if (initialized_) throw std::runtime_error("Worker: add_next_level_worker after init");
    manager_.add_next_level_at(worker_id, mailbox, mailbox_bytes, child_pid, granted_sets, supports_cohort_prepare);
}

void Worker::add_remote_l3_socket(
    int32_t worker_id, uint64_t session_id, const std::string &transport_name, const std::string &host, uint16_t port,
    const std::string &health_host, uint16_t health_port, double attach_timeout_s, double runtime_timeout_s
) {
    if (initialized_) throw std::runtime_error("Worker: add_remote_l3_socket after init");
    auto transport = std::make_unique<RemoteL3SocketTransport>(
        host, port, health_host, health_port, attach_timeout_s, runtime_timeout_s
    );
    transport->expect_hello_ready(session_id, worker_id, transport_name);
    manager_.add_next_level_endpoint(
        std::make_unique<RemoteL3Endpoint>(worker_id, session_id, transport_name, std::move(transport))
    );
}

void Worker::add_mpi_group_mailbox(
    const std::vector<int32_t> &worker_ids, const std::vector<uint64_t> &session_ids, void *mailbox,
    size_t mailbox_bytes, int mpirun_pid, double runtime_timeout_s
) {
    if (initialized_) throw std::runtime_error("Worker: add_mpi_group_mailbox after init");
    if (worker_ids.empty() || worker_ids.size() != session_ids.size()) {
        throw std::invalid_argument("Worker: MPI group worker_ids and session_ids must have the same non-zero size");
    }
    auto channel = std::make_shared<MpiGroupMailboxChannel>(
        mailbox, mailbox_bytes, static_cast<int32_t>(worker_ids.size()), mpirun_pid, runtime_timeout_s
    );
    for (size_t rank = 0; rank < worker_ids.size(); ++rank) {
        manager_.add_next_level_endpoint(
            std::make_unique<MpiGroupMailboxEndpoint>(
                worker_ids[rank], session_ids[rank], static_cast<int32_t>(rank), channel
            )
        );
    }
}

void Worker::add_remote_l3_mpi(
    int32_t worker_id, uint64_t session_id, const std::string &transport_name,
    const std::shared_ptr<MpiDirectTransportHub> &hub, double attach_timeout_s, double runtime_timeout_s,
    int32_t remote_worker_level, bool stage_l3_host_buffers, bool stage_l2_host_none, bool local_host
) {
    if (initialized_) throw std::runtime_error("Worker: add_remote_l3_mpi after init");
    const bool subworker = remote_worker_level == 0;
    if (!subworker && remote_worker_level != 2 && remote_worker_level != 3) {
        throw std::invalid_argument("MPI executor must be an L2, L3 or CPU SubWorker");
    }
    const auto kind = subworker                ? WorkerEndpointKind::MPI_SUB :
                      remote_worker_level == 2 ? WorkerEndpointKind::REMOTE_L2 :
                                                 WorkerEndpointKind::REMOTE_L3;
    const bool deferred_progress = subworker || remote_worker_level == 2 || transport_progress_ != nullptr;
    auto transport =
        std::make_unique<MpiDirectTransport>(hub, worker_id, attach_timeout_s, runtime_timeout_s, deferred_progress);
    transport->expect_hello_ready(remote_worker_level == 2, stage_l3_host_buffers);
    auto endpoint = std::make_unique<RemoteL3Endpoint>(
        worker_id, session_id, transport_name, std::move(transport), kind, stage_l3_host_buffers, stage_l2_host_none,
        local_host
    );
    if (subworker) {
        manager_.add_sub_endpoint(std::move(endpoint));
    } else {
        manager_.add_next_level_endpoint(std::move(endpoint));
    }
}

void Worker::set_transport_progress(std::shared_ptr<SchedulerTransportProgress> progress) {
    if (initialized_ || transport_progress_) throw std::logic_error("Worker: transport progress already configured");
    transport_progress_ = std::move(progress);
}

void Worker::init() {
    if (initialized_) throw std::runtime_error("Worker: already initialized");

    // Start WorkerManager first — creates endpoint lanes.
    // The on_complete callback routes through the Scheduler's worker_done().
    manager_.start(
        &allocator_,
        [this](WorkerCompletion completion) {
            if (completion.execution_unconfirmed) {
                // Route shutdown is a local event. Retain the run, ring slots
                // and Python keepalives for whole-tree teardown.
                const auto run = allocator_.slot_state(completion.task_slot)->run_id;
                scheduler_.stop_dispatch_from_progress();
                orchestrator_.abandon_from_progress(
                    run, std::make_exception_ptr(std::runtime_error(completion.error_message))
                );
                manager_.request_peer_cancel(run);
                return;
            }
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
        &tensormap_, &allocator_, &scope_, &ready_sub_queue_, &ready_next_level_queues_, &manager_,
        [this] {
            scheduler_.notify_ready();
        },
        &targeted_sub_queues_
    );

    Scheduler::Config cfg;
    cfg.ring = &allocator_;
    cfg.ready_sub_queue = &ready_sub_queue_;
    cfg.targeted_sub_queues = &targeted_sub_queues_;
    cfg.ready_next_level_queues = &ready_next_level_queues_;
    cfg.manager = &manager_;
    cfg.transport_progress = transport_progress_;
    cfg.enqueue_ready_cb = [this](TaskSlot slot) {
        orchestrator_.enqueue_ready(slot);
    };
    cfg.active_run_cb = [this] {
        return orchestrator_.dispatchable_run_id();
    };
    if (transport_progress_ && transport_progress_->has_parent_route()) {
        cfg.nested_depth_cb = [this](RunId id) {
            return orchestrator_.nested_depth(id);
        };
    }
    cfg.preparable_runs_cb = [this] {
        return orchestrator_.preparable_run_ids();
    };
    cfg.preparation_ordered_run_cb = [this] {
        return orchestrator_.preparation_ordered_run_id();
    };
    cfg.held_enqueue_runs_cb = [this] {
        return orchestrator_.held_enqueue_run_ids();
    };
    cfg.can_stage_run_on_worker_cb = [this](RunId run_id, int32_t worker_id) {
        return orchestrator_.can_stage_run_on_worker(run_id, worker_id);
    };
    cfg.early_launch_runs_cb = [this] {
        return orchestrator_.early_launch_run_ids();
    };
    cfg.on_consumed_cb = [this](TaskSlot slot) {
        orchestrator_.on_consumed(slot);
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
