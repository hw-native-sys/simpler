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
#include <unistd.h>

#include <atomic>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#ifdef __linux__
#include <sys/mman.h>
#endif

#include "device/graph_image_source.h"
#include "aicpu/device_time.h"
#include "aicpu/device_phase_aicpu.h"
#include "aicpu/device_run_result_aicpu.h"
#include "aicpu/device_run_result_base_aicpu.h"
#include "callable_protocol.h"
#include "dispatch_payload.h"
#include "runtime.h"
#include "spin_hint.h"

// Runtime headers (full struct definition for create/destroy + SIMPLER_SCOPE)
#include "runtime_core.h"
#include "runtime_types.h"
#include "shared_memory.h"

// Performance profiling headers
#include "aicpu/chip_swimlane_collector_aicpu.h"
#include "aicpu/args_dump_aicpu.h"
#include "common/chip_swimlane_profiling.h"
#include "common/run_terminal_accumulator.h"
#include "common/unified_log.h"

// Register-based communication

#include "aicpu/platform_aicpu_affinity.h"
#include "aicpu/platform_regs.h"
#include "common/platform_config.h"
#include "utils/thread_completion_gate.h"

// Core type definitions
#include "common/core_type.h"

// CoreCallable for resolved dispatch address
#include "callable.h"

// Scheduler data structures (CoreExecState, CoreTracker, etc.)
#include "scheduler/scheduler_types.h"

// Scheduler context class
#include "scheduler/scheduler_context.h"

static int32_t read_runtime_status(Runtime *runtime) {
    if (runtime == nullptr) {
        return 0;
    }

    void *sm = runtime->get_gm_sm_ptr();
    if (sm == nullptr) {
        return 0;
    }

    auto *header = static_cast<SharedMemoryHeader *>(sm);
    int32_t sched_error_code = header->sched_error_code.load(std::memory_order_acquire);
    return runtime_status_from_error_code(sched_error_code);
}

// Each outer Graph task occupies at most one prepare slot at a time, including
// when a bounded preparation slice requeues it. Ordinary runs also poll the queue.
static bool init_graph_prepare_queue(RuntimeContext &context, bool has_graphs) {
    auto &tasks = context.sm_handle->header->tasks;
    uint64_t shells = 0;
    if (has_graphs) {
        for (int32_t id = 0; id < tasks.total_tasks; ++id) {
            if (tasks.get_slot_state_by_task_id(id).task_kind == TaskKind::GRAPH) ++shells;
        }
    }
    auto &queue = context.scheduler->graph_prepare_queue;
    uint64_t capacity = 2;  // The MPMC sequence protocol requires at least two slots.
    while (capacity < shells)
        capacity *= 2;
    ready_queue_init_data_from_layout(&queue, capacity);
    queue.slots = nullptr;
    if (shells == 0) return true;
    queue.slots = new (std::nothrow) ChipReadyQueueSlot[capacity];
    if (queue.slots == nullptr) return false;
    queue.seed_slots();
    return true;
}

static RuntimeContext *rt{nullptr};

struct LegacyAicpuExecutor {
    // ===== Thread management state =====
    std::atomic<int32_t> thread_idx_{0};
    std::atomic<bool> init_done_{false};
    std::atomic<bool> init_failed_{false};

    // Parallel-handshake coordination (see LegacyAicpuExecutor::init). hs_setup_done_
    // is published by the leader once the shared pre-handshake setup is visible;
    // hs_arrived_ is the barrier counting threads that finished their core slice.
    // hs_thread_seq_ hands out a distinct [0, nthreads) index when the platform
    // exposes no affinity idx (sim, where platform_aicpu_affinity_thread_idx()
    // is -1 during init) so the threads don't all collapse to leader 0.
    std::atomic<bool> hs_setup_done_{false};
    std::atomic<int32_t> hs_arrived_{0};
    std::atomic<int32_t> hs_thread_seq_{0};

    // Parallel-boot-classify coordination (see LegacyAicpuExecutor::run). classify_ready_
    // is published by the boot leader once its leader-only orchestration setup is
    // visible; classify_arrived_ is the barrier counting threads that finished
    // their slice of the initial classify. Both are one-shot per run and reset in
    // deinit().
    std::atomic<bool> classify_ready_{false};
    std::atomic<int32_t> classify_arrived_{0};

    int32_t aicpu_thread_num_{0};

    // ===== Task queue state (managed by scheduler ready queues) =====

    simpler::ThreadCompletionGate completion_gate_;
    std::atomic<bool> runtime_init_ready_{false};

    // This run's terminal record, in the three stages every producer uses.
    // `terminal_` folds each participant's first failure as it retires;
    // `normal_path_claims_` counts the participants that positively reached the
    // end of their audited path, so a run is a success only when every one of
    // them did rather than when none of them complained; `terminal_publisher_`
    // carries the finalizer's decision across teardown to the sole cleanup owner
    // that publishes it. No diagnostic payload: this runtime's failure detail is
    // the AICore run control, which the supervisor latches into the shared
    // header, and the header is already the record's code.
    RunTerminalAccumulator terminal_;
    std::atomic<int32_t> normal_path_claims_{0};
    RunTerminalPublisher terminal_publisher_;

    // Per-Worker arena backing the RuntimeContext + sm_handle + orch/sched/mailbox
    // sub-regions (created in runtime_create_from_sm, released in runtime_destroy).
    // Default-constructed: libc-backed backend, no ctx.
    DeviceArena runtime_arena_;

    // ===== Scheduler context (owns all dispatch/completion/drain state) =====
    SchedulerContext sched_ctx_;

    // ===== Methods =====
    int32_t init(Runtime *runtime);
    int32_t run(Runtime *runtime);
    void deinit(Runtime *runtime);
    void reset_entry_state();
    void snapshot_run_terminal(Runtime *runtime);
    void handoff_run_terminal();
};

static LegacyAicpuExecutor g_aicpu_executor;

extern "C" __attribute__((visibility("default"))) void aicpu_reset_execution_entry() {
    g_aicpu_executor.reset_entry_state();
}

extern "C" int32_t aicpu_release_callables() {
    return rt != nullptr || g_aicpu_executor.init_done_.load(std::memory_order_acquire) ||
                   g_aicpu_executor.runtime_init_ready_.load(std::memory_order_acquire) ?
               -1 :
               0;
}

// ===== LegacyAicpuExecutor Method Implementations =====

int32_t LegacyAicpuExecutor::init(Runtime *runtime) {
    if (runtime == nullptr) {
        LOG_ERROR("runtime is nullptr");
        init_failed_.store(true, std::memory_order_release);
        return -1;
    }

    // All AICPU threads enter init. The per-core AICore handshake is the
    // dominant preamble cost (serial MMIO, ~217 µs of ~283 µs for 72 cores), so
    // it is parallelized: the leader (tidx 0) does the shared setup, every
    // thread handshakes a disjoint slice of cores, then the leader finishes init
    // after a barrier. Non-leaders spin on init_done_.
    int32_t nthreads = runtime->dev.aicpu_thread_num;
    if (nthreads == 0) nthreads = 1;
    if (nthreads < 1 || nthreads > MAX_AICPU_THREADS) {
        LOG_ERROR("Invalid aicpu_thread_num: %d", nthreads);
        init_failed_.store(true, std::memory_order_release);
        return -1;
    }
    // Each thread needs a distinct index in [0, nthreads) to pick the leader and
    // partition the cores. Onboard the gate filter assigns it (exec_idx); sim's
    // gate does not, so platform_aicpu_affinity_thread_idx() is -1 here for every
    // thread — hand those a distinct index from a counter (mirrors run()'s
    // thread_idx_++ fallback) instead of collapsing them all to leader 0, which
    // would run pre_/post_handshake_init on every thread and race the shared
    // scheduler state. Exactly nthreads threads reach init (the gate drops the
    // rest), so the counter yields a gap-free [0, nthreads).
    int32_t tidx = platform_aicpu_affinity_thread_idx();
    if (tidx < 0) tidx = hs_thread_seq_.fetch_add(1, std::memory_order_acq_rel);
    // A thread whose index still falls outside [0, nthreads) owns no core slice:
    // handshake_partition would compute lo/hi past cores_total_num_ and index
    // all_handshakes[]/core_exec_states_ out of bounds. Reject it here (mirrors
    // the bounds guard already in run()). Fail only this thread and do NOT set
    // init_failed_ — that would make the valid peers abort before their
    // hs_arrived_ increment and hang the leader at the barrier below.
    if (tidx >= nthreads) {
        LOG_ERROR("AICPU affinity thread idx %d out of range [0,%d) in init", tidx, nthreads);
        return -1;
    }
    const bool is_leader = (tidx == 0);

    if (is_leader) {
        LOG_INFO("LegacyAicpuExecutor: Initializing");
        // The 0 → 1 fixup already applied above.
        aicpu_thread_num_ = nthreads;

        hs_arrived_.store(0, std::memory_order_relaxed);
        if (sched_ctx_.pre_handshake_init(runtime, aicpu_thread_num_, get_platform_regs()) != 0) {
            init_failed_.store(true, std::memory_order_release);
            hs_setup_done_.store(true, std::memory_order_release);
            return -1;
        }
        hs_setup_done_.store(true, std::memory_order_release);
    } else {
        while (!hs_setup_done_.load(std::memory_order_acquire)) {
            if (init_failed_.load(std::memory_order_acquire)) return -1;
            SPIN_WAIT_HINT();
        }
        if (init_failed_.load(std::memory_order_acquire)) return -1;
    }

    // All threads: handshake this thread's slice of cores in parallel.
    sched_ctx_.handshake_partition(runtime, tidx, nthreads);

    // Barrier: leader waits for every slice to finish, then completes init.
    hs_arrived_.fetch_add(1, std::memory_order_acq_rel);
    if (is_leader) {
        while (hs_arrived_.load(std::memory_order_acquire) < nthreads)
            SPIN_WAIT_HINT();
        completion_gate_.reset();
        if (sched_ctx_.post_handshake_init(runtime) != 0) {
            init_failed_.store(true, std::memory_order_release);
            init_done_.store(true, std::memory_order_release);
            return -1;
        }
        init_done_.store(true, std::memory_order_release);
        LOG_INFO("LegacyAicpuExecutor: Init complete");
    } else {
        while (!init_done_.load(std::memory_order_acquire)) {
            if (init_failed_.load(std::memory_order_acquire)) return -1;
        }
        if (init_failed_.load(std::memory_order_acquire)) return -1;
    }
    return 0;
}

/**
 * Shutdown AICore - Send exit signal via registers to all AICore kernels
 */
int32_t LegacyAicpuExecutor::run(Runtime *runtime) {
    int32_t affinity_exec_idx = platform_aicpu_affinity_thread_idx();
    int32_t thread_idx = (affinity_exec_idx >= 0) ? affinity_exec_idx : (thread_idx_++);
    if (thread_idx < 0 || thread_idx >= aicpu_thread_num_ || thread_idx >= MAX_AICPU_THREADS) {
        LOG_ERROR(
            "Thread index %d out of bounds (active=%d max=%d exec_idx=%d)", thread_idx, aicpu_thread_num_,
            MAX_AICPU_THREADS, affinity_exec_idx
        );
        return -1;
    }
    int32_t run_rc = 0;

    // Boot: the last AICPU thread (aicpu_thread_num_ - 1) performs the one-time
    // host-orch attach. host_build_graph's orchestrator already ran on the host,
    // and every cross-task reference it wrote is an offset from its own block, so
    // the SM/arena this thread sees need no address fixup. This thread attaches
    // the prebuilt arena, points the SM
    // handle's task-header pointers at the device SM WITHOUT resetting the
    // host-populated data, hands the host-computed task count to the scheduler,
    // and releases the other threads. It then falls through and schedules its own
    // cores like every other thread — host_build_graph has no device-side
    // orchestrator, so there is no orch/sched split.
    if (thread_idx == aicpu_thread_num_ - 1) {
        void *prebuilt_arena = runtime->get_prebuilt_arena_base();
        size_t off_runtime = runtime->get_prebuilt_runtime_offset();

        // A boot failure falls through to the common teardown at the end of
        // run() — it must NOT return early. This thread owns a core slice
        // (handshake_partition assigns [lo, total) to the last thread), so an
        // early return would skip shutdown(thread_idx) — leaving its AICore
        // cores spinning on an unclosed register window — and the completion
        // gate never opens, so the host hangs into the op-execute
        // timeout (507018) instead of seeing the failure. On failure: record it
        // in run_rc, leave rt null so the dispatch block below skips, and still
        // publish runtime_init_ready_ (single point at the block's end) so the
        // peer threads stop spinning.
        bool boot_ok = (prebuilt_arena != nullptr);
        if (!boot_ok) {
            LOG_ERROR("Thread %d: host-orch: prebuilt_arena_base is null", thread_idx);
            rt = nullptr;
            run_rc = -1;
        }

        if (boot_ok) {
            runtime_arena_.attach(prebuilt_arena, DeviceArena::kDefaultBaseAlign);
            rt = reinterpret_cast<RuntimeContext *>(static_cast<char *>(prebuilt_arena) + off_runtime);
            runtime_wire_arena_pointers(runtime_arena_, rt->prebuilt_layout, rt);

            void *sm_ptr = runtime->get_gm_sm_ptr();
            // The image the host shipped is pitched to the submitted task count,
            // not to the count the table was dimensioned for, and the device region
            // holds exactly that image — so its size comes from the same pitch.
            // attach_populated rejects a pitch outside (0, task_capacity] and a
            // region too small for it.
            const uint64_t live_slots =
                sm_layout::live_slot_pitch(static_cast<uint64_t>(runtime->dev.host_total_tasks));
            const auto *initial =
                sm_ptr == nullptr ? nullptr : static_cast<SharedMemoryHeader *>(sm_ptr)->tasks.initial_storage;
            const uint64_t sm_size =
                initial == nullptr ?
                    runtime->dev.sm_image_bytes :
                    sm_layout::segment_offsets(sm_layout::image_extents({live_slots, 0, 0, 0})).fanin_pool;
            if (!rt->sm_handle->attach_populated(
                    sm_ptr, sm_size, rt->prebuilt_layout.task_capacity, live_slots, sm_size
                )) {
                LOG_ERROR("Thread %d: host-orch: sm_handle->attach_populated failed", thread_idx);
                rt = nullptr;
                run_rc = -1;
                boot_ok = false;
            } else if (!rt->scheduler->init_data_from_layout(rt->prebuilt_layout.sched, runtime_arena_, sm_ptr)) {
                LOG_ERROR("Thread %d: host-orch: scheduler init_data_from_layout failed", thread_idx);
                rt = nullptr;
                run_rc = -1;
                boot_ok = false;
            } else {
                // Queue headers are set, so the slot arrays can take their ramp,
                // and the mailbox ring gets its cursors and publication gates.
                // All of it precedes runtime_init_ready_, which is what releases
                // the peer threads into the dispatch loop, so neither a push nor a
                // completion message sees an uninitialized region.
                //
                // Both regions sit in the device-only zone, so their bytes are
                // whatever the pooled arena last held, and each one's empty state is
                // whatever its own initializer writes — a ready queue's is a
                // sequence ramp (slot i holds i), the mailbox's is zeroed cursors
                // and publication gates. Zeroing the region is a substitute for
                // neither call.
                // The attach view is valid; no classification or dispatch is released yet.
                // Prepared arguments survive, while progress belongs to this invocation.
                rt->sm_handle->header->reset_execution_state(initial);
                rt->scheduler->seed_queue_slots();
                rt->aicore_mailbox->init_empty();
                if (!init_graph_prepare_queue(*rt, runtime->has_recorded_graphs())) {
                    LOG_ERROR("Thread %d: host-orch: Graph prepare queue allocation failed", thread_idx);
                    runtime_destroy(rt, runtime_arena_);
                    rt = nullptr;
                    run_rc = -1;
                    boot_ok = false;
                }
            }
        }

        if (boot_ok) {
            sched_ctx_.bind_runtime(rt);

            // Latch the host-built task count (on_graph_attached sets total_tasks_)
            // BEFORE the runtime_init_ready_ release below — that store is the barrier
            // that unblocks the scheduler threads. Otherwise they would acquire
            // runtime_init_ready_ with total_tasks_=0 and race to an early exit before
            // the host task count is visible (host-orch has no concurrent orchestrator
            // to keep them alive).
            // NOTE: do NOT call rt_orchestration_done(rt) here. The HOST already
            // called it in run_host_orchestration; the orchestrator's own
            // task-allocator pointers name host memory the device never reads, so
            // mark_done()'s active_count() read would dereference it and fault the
            // AICPU. on_graph_attached only needs total_tasks and the scalar
            // orchestrator.inline_completed_tasks, both already valid.
            sched_ctx_.on_graph_attached(rt, thread_idx, runtime->dev.host_total_tasks);
            LOG_INFO("Thread %d: host-orch boot complete (%d tasks)", thread_idx, runtime->dev.host_total_tasks);
        }

        // Publish "leader setup done" (SM attached, task count latched, queues
        // allocated). Every thread then classifies its slice below before any of
        // them may dispatch — the leader holds runtime_init_ready_ until then.
        classify_ready_.store(true, std::memory_order_release);
    }

    // Parallel initial classify. Every AICPU thread waits for the leader's
    // orchestration setup, seeds its disjoint slice of the whole graph's ready
    // set + wake lists, then barriers. Only once all slices are done does the
    // leader publish runtime_init_ready_, so no thread dispatches against a
    // half-seeded graph. This replaces the O(total_tasks) serial classify the
    // leader used to run alone while the others idle-waited.
    while (!classify_ready_.load(std::memory_order_acquire)) {
        SPIN_WAIT_HINT();
    }
    if (!sched_ctx_.is_completed() && rt != nullptr) {
        // This thread's own view of the Definition section, built here and passed
        // down: a launch package belongs to the thread that entered with it.
        sched_ctx_.classify_partition(thread_idx, aicpu_thread_num_, graph_image_view_for_reader(*runtime));
    }
    classify_arrived_.fetch_add(1, std::memory_order_acq_rel);
    if (thread_idx == aicpu_thread_num_ - 1) {
        while (classify_arrived_.load(std::memory_order_acquire) < aicpu_thread_num_) {
            SPIN_WAIT_HINT();
        }
        runtime_init_ready_.store(true, std::memory_order_release);
    } else {
        while (!runtime_init_ready_.load(std::memory_order_acquire)) {
            SPIN_WAIT_HINT();
        }
    }

    // Every AICPU thread schedules its assigned cores.
    bool normal_path = true;
    if (!sched_ctx_.is_completed()) {
        if (rt == nullptr) {
            LOG_ERROR("Thread %d: rt is null after a failed boot, skipping dispatch", thread_idx);
            // This thread retires its cores below but never dispatched, so it
            // has no outcome to contribute and cannot vouch for a normal path.
            // The boot leader that left rt null is the one that reports the
            // failure.
            normal_path = false;
        } else {
            int32_t completed = sched_ctx_.resolve_and_dispatch(runtime, thread_idx);
            if (completed < 0) {
                LOG_ERROR("Thread %d: Scheduler failed with rc=%d", thread_idx, completed);
                run_rc = completed;
            } else {
                LOG_INFO("Thread %d: Executed %d tasks from runtime", thread_idx, completed);
            }
        }
    }

    // Always shutdown AICore — even if sched_ctx_.completed_ was already true.
    int32_t shutdown_rc = sched_ctx_.shutdown(runtime, thread_idx);
    // Both outcomes reach the terminal record before this thread's arrival, and
    // with the state that produced each: folding shutdown_rc into run_rc first
    // would publish a teardown failure as an execution one.
    terminal_.record_participant(run_rc, shutdown_rc);
    if (normal_path) {
        normal_path_claims_.fetch_add(1, std::memory_order_acq_rel);
    }
    if (shutdown_rc != 0 && run_rc == 0) {
        run_rc = shutdown_rc;
    }

    LOG_INFO("Thread %d: Completed", thread_idx);

    completion_gate_.arrive_and_finalize_if_last(aicpu_thread_num_, [&] {
        // Every other participant's writes are visible here — the gate's
        // arrival is acq_rel and this is the thread that closed it — and
        // nothing has torn the runtime down yet, so this is the one point where
        // the run's final state can be read. Deciding the record here and
        // committing it after teardown is what keeps a teardown fault from
        // landing behind an already-published success.
        snapshot_run_terminal(runtime);
        aicpu_publish_task_timing_tail_usage(aicpu_thread_num_);
        // Destroy the host_build_graph runtime. sm_handle / rt are recreated
        // every run, so always tear them down here.
        if (rt != nullptr) {
            rt->scheduler->print_queues();
            delete[] rt->scheduler->graph_prepare_queue.slots;
            rt->scheduler->graph_prepare_queue.slots = nullptr;
            // A Graph's expansion storage is the tail of its outer task's heap
            // allocation, so it retires with that allocation; nothing here owns
            // a separate block to release.
            runtime_destroy(rt, runtime_arena_);
            rt = nullptr;
        }
    });

    return run_rc;
}

void LegacyAicpuExecutor::snapshot_run_terminal(Runtime *runtime) {
    // The shared header outranks a participant's own return: the resolution
    // thread latches a scheduler timeout there and still returns a
    // non-negative completed count, so a record folded from returns alone
    // would call that run a success.
    const int32_t header_status = read_runtime_status(runtime);
    const bool normal_path = normal_path_claims_.load(std::memory_order_acquire) == aicpu_thread_num_;
    // The thread that claimed a core may finish waiting for its ACK after a
    // peer has already returned from shutdown. All claimants have arrived here.
    const int32_t retirement_rc = sched_ctx_.retirement_error();
    terminal_.record_participant(0, retirement_rc);
    terminal_publisher_.take(
        run_terminal_select(normal_path, header_status, terminal_), &retirement_rc,
        retirement_rc ? sizeof(retirement_rc) : 0
    );
}

void LegacyAicpuExecutor::handoff_run_terminal() {
    if (!terminal_publisher_.handoff()) {
        // Nothing to publish is the normal shape for a run that never reached
        // its rendezvous; a refused record is a producer defect. Either way the
        // host reads the run as undecided, so say which one happened.
        LOG_INFO("%s", "aicpu_execute: no terminal record handed off for this run");
    }
}

void LegacyAicpuExecutor::reset_entry_state() {
    // Only invocation-private coordination is reset. The terminal publisher
    // and resource owners remain valid through teardown and publication.
    completion_gate_.reset();
    runtime_init_ready_.store(false, std::memory_order_release);
    terminal_.reset();
    normal_path_claims_.store(0, std::memory_order_release);
    aicpu_thread_num_ = 0;
    init_done_.store(false, std::memory_order_release);
    init_failed_.store(false, std::memory_order_release);
    hs_setup_done_.store(false, std::memory_order_release);
    hs_arrived_.store(0, std::memory_order_release);
    hs_thread_seq_.store(0, std::memory_order_release);
    classify_ready_.store(false, std::memory_order_release);
    classify_arrived_.store(0, std::memory_order_release);
    thread_idx_.store(0, std::memory_order_release);
}

void LegacyAicpuExecutor::deinit(Runtime * /*runtime*/) {
    // Reset all SchedulerContext-owned state in one place.
    sched_ctx_.deinit();

    // Clear the file-scope runtime pointer (freed by the last scheduler thread before deinit).
    rt = nullptr;

    reset_entry_state();
    LOG_INFO("DeInit: Runtime execution state reset");

    LOG_INFO("DeInit: LegacyAicpuExecutor reset complete");
}

// ===== Public Entry Point =====

extern "C" int32_t aicpu_prewarm_callable(Runtime *runtime) {
    // host_build_graph host-orch: the orchestration .so is dlopen'd on the HOST
    // during prepare_callable_impl and the whole task graph is built host-side,
    // so there is no device-side orchestrator .so to pre-load — prewarm is a
    // no-op. The symbol is retained because the platform onboard kernel
    // (src/a2a3/platform/onboard/aicpu/kernel.cpp) links it strongly via
    // simpler_aicpu_prewarm_callable; removing it would break the onboard link.
    (void)runtime;
    return 0;
}

/**
 * aicpu_execute - Main AICPU kernel execution entry point
 *
 * This is called by DynTileFwkBackendKernelServer in kernel.cpp.
 * Orchestrates the complete task runtime execution:
 * 1. Initialize executor: all threads enter init(), which handshakes the cores
 *    in parallel and barriers internally until init is complete (or a thread
 *    failed); its return value is authoritative on every thread.
 * 2. Execute tasks on managed cores
 * 3. Cleanup when last thread finishes
 *
 * @param runtime Pointer to Runtime structure
 * @return 0 on success, non-zero on error
 */
extern "C" int32_t aicpu_execute(Runtime *runtime) {
    if (runtime == nullptr) {
        LOG_ERROR("%s", "Invalid argument: null Runtime pointer");
        return -1;
    }

    LOG_INFO("%s", "aicpu_execute: Starting AICPU kernel execution");

    // init() barriers every thread internally until init is complete on the
    // leader (or a thread failed), then returns the status — so a non-zero
    // return is authoritative on all threads and no extra spin is needed.
    if (g_aicpu_executor.init(runtime) != 0) {
        LOG_ERROR("%s", "aicpu_execute: Initialization failed, aborting execution");
        return -1;
    }

    int32_t rc = g_aicpu_executor.run(runtime);
    if (rc != 0) {
        LOG_ERROR("aicpu_execute: Thread execution failed with rc=%d", rc);
    }

    int32_t runtime_rc = read_runtime_status(runtime);

    // The finalizer publishes cleanup eligibility only after runtime destruction.
    if (g_aicpu_executor.completion_gate_.claim_cleanup()) {
        LOG_INFO("aicpu_execute: All threads finished, cleaning up");
        g_aicpu_executor.deinit(runtime);
        g_aicpu_executor.handoff_run_terminal();
    }

    if (runtime_rc != 0) {
        LOG_ERROR("aicpu_execute: simpler runtime failed with rc=%d", runtime_rc);
        return runtime_rc;
    }

    if (rc != 0) {
        return rc;
    }

    LOG_INFO("%s", "aicpu_execute: Kernel execution completed successfully");
    return 0;
}
