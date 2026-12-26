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

#include "aicpu/device_phase_aicpu.h"
#include "aicpu/platform_regs.h"
#include "common/chip_swimlane_profiling.h"
#include "common/idle_core_hint.h"
#include "common/unified_log.h"
#include "scheduler_types.h"
#include "tensormap_and_ringbuffer/cancelled_run_result.h"

#include "scheduler/scheduler.h"
#include "tensormap_and_ringbuffer/scheduler_failure.h"
#include "tensormap_and_ringbuffer/scheduler_timeout.h"

#include "aicore_completion_mailbox.h"
#include "dispatch_payload.h"

// runtime.h pulls in Handshake, which this header only forward-declares.
// RUNTIME_MAX_WORKER derives from the same platform core count in both headers.
#ifndef RUNTIME_MAX_WORKER
#define RUNTIME_MAX_WORKER PLATFORM_MAX_CORES
#endif

// Forward declarations — avoid pulling in full headers for pointer/reference params.
class Runtime;
struct Handshake;
struct RuntimeContext;

/**
 * SchedulerContext: owns all scheduler-side state and methods.
 *
 * Held as a member of AicpuExecutor (sched_ctx_).  The single public entry
 * point is resolve_and_dispatch(), called once per scheduler thread.
 *
 * All dispatch/completion/drain/cold-path logic is implemented as private
 * member methods, split across the following files:
 *   - scheduler_completion.cpp  (completion polling, drain protocol)
 *   - scheduler_cold_path.cpp   (core retirement, stall diagnostics, profiling)
 *   - scheduler_failure.cpp     (shared TMR failure handling)
 *   - scheduler_dispatch.cpp    (task dispatch loop and helpers)
 */
class SchedulerContext {
    friend class MixAdmissionTestPeer;
    friend class UnifiedReadyWaveTestPeer;

public:
    // =========================================================================
    // Lifecycle
    // =========================================================================

    // Initialize scheduler state from the given runtime and thread layout. Split
    // into three parts so the per-core AICore handshake — a serial, MMIO-bound
    // loop that dominates preamble (~217 µs of ~283 µs for 72 cores) — can run in
    // parallel across all AICPU threads. Orchestrated by AicpuExecutor::init:
    // the leader runs pre_handshake_init, every thread handshakes a disjoint
    // slice of cores via handshake_partition, then the leader runs
    // post_handshake_init after a barrier.
    //
    // Leader-only: per-core state + config + swimlane buffers + core count. Must
    // be published before any thread enters handshake_partition. Returns 0 on
    // success, negative on failure.
    int32_t
    pre_handshake_init(Runtime *runtime, int32_t aicpu_thread_num, int32_t sched_thread_num, uint64_t regs_base);
    // All threads: handshake this thread's contiguous slice [lo, hi) of cores
    // (partitioned by tidx/nthreads). Each core is touched by exactly one thread.
    void handshake_partition(Runtime *runtime, int32_t tidx, int32_t nthreads);
    // Handshake exactly the cores this scheduler thread will later manage:
    // clusters {tidx, tidx+active, ...}, cluster ci =
    // {ci, N/3+2ci, N/3+2ci+1} (blocked layout: [0,N/3) AIC, [N/3,N) AIV). Matches
    // assign_cores_to_threads' round-robin so handshake warms the same
    // core_exec_states_ the thread later dispatches from.
    void handshake_owned_clusters(Runtime *runtime, int32_t tidx, int32_t active_threads);
    // Barrier-free counterpart of assign_cores_to_threads: thread tidx populates
    // its own CoreTracker + per-core payload state for the clusters it owns, right
    // after handshaking them — no all-thread barrier or leader post_handshake_init.
    void assign_own_clusters(Runtime *runtime, int32_t tidx);
    // Latch completion + shutdown cores on a handshake failure seen without the
    // barrier (non-DFX path). Idempotent.
    void abort_and_shutdown(Runtime *runtime);
    // The DFX leader publishes the core mapping and initializes profiling
    // after all scheduler threads have finished assigning cores.
    void post_handshake_profiling_init(Runtime *runtime);
    bool handshake_failed() const { return handshake_failed_.load(std::memory_order_acquire); }
    // Leader-only, after the handshake barrier: build worker-id lists, assign
    // cores, and initialize profiling subsystems and payloads.
    int32_t post_handshake_init(Runtime *runtime);

    // Reset run coordination and bindings. Per-core state is initialized on entry.
    // Called by AicpuExecutor::deinit() during per-run teardown.
    void deinit();

    // =========================================================================
    // Per-thread execution entry points (called by AicpuExecutor::run)
    // =========================================================================

    // Setup releases waiting schedulers. Local failures stop dispatch and use per-thread retirement.
    // Shared failures, progress timeouts and explicit aborts elect one emergency retirement owner.
    __attribute__((noinline, cold)) void
    handle_failure(Runtime *runtime, int32_t thread_idx, const simpler::tmr::Failure &failure);
    __attribute__((noinline, cold)) void
    handle_failure(int32_t thread_idx, simpler::tmr::LocalSchedulerFailure failure);

    // Main scheduler thread entry: poll completion + dispatch ready tasks.
    int32_t resolve_and_dispatch(Runtime *runtime, int32_t thread_idx);

    // Every thread with a valid run index calls shutdown before the completion gate.
    // On a bound, decoupled 4-thread / 72-core run, a successful handoff
    // leaves each scheduler 18 cores. The orchestrator retires the other
    // 18 in one batch. On abort it covers only the six-core groups already
    // handed off. Schedulers that miss the handoff keep all 24 cores.
    // A core without an exit acknowledgment stays gated for device recovery.
    int32_t shutdown(int32_t thread_idx, Runtime *runtime);

    // Final consumers read this after every participant has joined. A zero
    // result alone does not prove that all cores or asynchronous work retired.
    int32_t retirement_error() const { return retirement_error_.load(std::memory_order_acquire); }
    // After all participants join, each active worker covers one report and
    // one gate. Unused slots beyond cores_total_num_ still need maintenance.
    bool active_workers_clean_invalidated() const noexcept {
        if (cores_total_num_ <= 0 || cores_total_num_ > RUNTIME_MAX_WORKER ||
            fatal_shutdown_started_.load(std::memory_order_acquire) ||
            handshake_failed_.load(std::memory_order_acquire) ||
            retirement_error_.load(std::memory_order_acquire) != 0) {
            return false;
        }
        return released_clean_count_.load(std::memory_order_acquire) == cores_total_num_;
    }
    // Only the last participant may call this, after all producers joined.
    void drain_cancelled_run(uint64_t deadline, KernelErrorCleanup &result);

    // Run all post-orchestration scheduler bookkeeping:
    //  - stores the final task count supplied by the orchestrator
    //  - folds inline_completed_tasks into completed_tasks_
    //  - publishes orchestrator_done_ before reporting a fatal orchestration error to handle_failure()
    // Callers must invoke rt_orchestration_done(rt) before this — that
    // step belongs to the orchestrator lifecycle, not the scheduler.
    void on_orchestration_done(Runtime *runtime, RuntimeContext *rt, int32_t thread_idx, int32_t total_tasks);

    // Bind the RuntimeContext scheduler pointer. Required in device-orchestration
    // mode where rt is created by the orchestrator thread after init().
    void bind_runtime(RuntimeContext *rt);

    // Serial orch->sched mode pre-dispatch wait. No AICore dispatch happens
    // before orchestrator_done_.
    void wait_for_orchestration_done_before_dispatch(Runtime *runtime, int32_t thread_idx);

    // =========================================================================
    // State queries / external synchronization points
    // =========================================================================

    int32_t aic_count() const { return aic_count_; }
    int32_t aiv_count() const { return aiv_count_; }
    int32_t cores_total_num() const { return cores_total_num_; }
    bool is_completed() const { return completed_.load(std::memory_order_acquire); }
    int32_t completed_tasks_count() const { return completed_tasks_.load(std::memory_order_acquire); }
    bool orchestration_done() const { return orchestrator_done_.load(std::memory_order_relaxed); }

private:
    friend class SchedulerContextTestPeer;
    // =========================================================================
    // State
    // =========================================================================

    // --- Scheduler binding & per-core runtime state ---
    alignas(64) SchedulerState *sched_{nullptr};
    RuntimeContext *rt_{nullptr};
    std::atomic<bool> runtime_bound_{false};

    // Per-core execution state, indexed by core_id (= worker_id)
    alignas(128) CoreExecState core_exec_states_[RUNTIME_MAX_WORKER]{};

    // Cluster-ordered core trackers, one per scheduler thread
    // Align per-thread 384B (3 x 128B) trackers to 128B L2 boundaries to avoid cross-thread sharing.
    alignas(128) CoreTracker core_trackers_[MAX_AICPU_THREADS];
    static_assert(sizeof(CoreTracker) % 128 == 0);
    IdleCoreHint idle_core_hints_[MAX_AICPU_THREADS];

    // early_dispatch_shape's batch-pop scratch, one set per scheduler thread. The
    // two arrays are indexed in lockstep: task_id_snapshots[i] is the tag batch[i]
    // was queued with. Pure scratch -- pop_shaped_batch writes every element a
    // later read touches, so nothing here carries meaning across calls or runs and
    // deinit() leaves it alone. It lives here rather than on that function's stack
    // so the TaskId array's default construction is paid once, at construction,
    // instead of on every dispatch attempt that finds a free core.
    struct alignas(64) EarlyStagingScratch {
        CapturedReadySlot batch[CoreTracker::MAX_CLUSTERS * 3];
        TaskId task_id_snapshots[CoreTracker::MAX_CLUSTERS * 3];
    };
    static_assert(sizeof(EarlyStagingScratch) == CoreTracker::MAX_CLUSTERS * 3 * 16);
    static_assert(sizeof(EarlyStagingScratch) % 128 == 0);
    // 128B-aligned per-thread scratch past the 64B-aligned idle_core_hints_ array.
    alignas(128) EarlyStagingScratch early_staging_[MAX_AICPU_THREADS];

    // Per-core dispatch payload storage: dual-buffer for pipelining.
    // buf_idx = reg_task_id & 1; adjacent dispatches alternate automatically.
    // 128B alignment keeps CL0 + args[0..7] on one 128B L2 line and isolates dual-buffer slots.
    alignas(128) DispatchPayload payload_per_core_[RUNTIME_MAX_WORKER][2];
    static_assert(sizeof(DispatchPayload) % 128 == 0);

    // Per-core deferred-completion software registration storage.  This has
    // the same runtime lifetime as payload_per_core_, but is kept out of the
    // dispatch payload so normal task dispatch layout and cache footprint stay
    // unchanged.
    DeferredCompletionSlab deferred_slab_per_core_[RUNTIME_MAX_WORKER][2];

    // sync_start drain coordination
    SyncStartDrainState drain_state_;
    std::atomic<uint64_t> drain_ack_tokens_[MAX_AICPU_THREADS]{};

#if SIMPLER_DFX
    SchedChipSwimlaneCounters sched_chip_swimlane_[MAX_AICPU_THREADS];
    // Cached once at init() from get_chip_swimlane_level(), AFTER
    // chip_swimlane_aicpu_init has latched this invocation's descriptor level.
    ChipSwimlaneLevel chip_swimlane_level_{ChipSwimlaneLevel::DISABLED};
#endif

    // --- Task-execution tracking ---
    alignas(64) std::atomic<int32_t> completed_tasks_{0};
    IdleDeadlines idle_deadlines_;
    // Only on_orchestration_done publishes the final count. Readers must
    // acquire orchestrator_done_ before using it, including for an empty run.
    alignas(64) int32_t total_tasks_{0};
    // Device orchestration: set by last orchestrator when graph is built; schedulers poll it.
    std::atomic<bool> orchestrator_done_{false};
    std::atomic<bool> completed_{false};
    std::atomic<bool> clean_dispatch_completed_{false};
    std::atomic<bool> fatal_shutdown_started_{false};
    // A timeout publisher reserves the shutdown path before publishing SIMPLER_ERROR_SCHEDULER_TIMEOUT.
    // Only a scheduler can finish that path, after capturing its running outputs.
    enum class ShutdownPath : uint8_t { Open, PublishingTimeout, SchedulerTimeout, Retiring };
    std::atomic<ShutdownPath> shutdown_path_{ShutdownPath::Open};
    // READY publishes completed initialization, or an opened window on startup
    // failure. REQUESTED retains an exit request before that publication. Only
    // the operation adding the second claim bit owns the core's window and return gate.
    // RELEASED follows clean-invalidation of the report and gate. On normal
    // retirement no AICPU thread may touch either line again during this run.
    // Stored per core inside CoreExecState::retirement_state and reset before
    // handshake in each generation.
    enum class RetirementBit : uint8_t { Ready, Requested, Released, Count };
    static constexpr uint8_t RETIREMENT_READY = 1u << static_cast<uint8_t>(RetirementBit::Ready);
    static constexpr uint8_t RETIREMENT_REQUESTED = 1u << static_cast<uint8_t>(RetirementBit::Requested);
    static constexpr uint8_t RETIREMENT_RELEASED = 1u << static_cast<uint8_t>(RetirementBit::Released);
    static constexpr uint8_t RETIREMENT_STATE_MASK = (1u << static_cast<uint8_t>(RetirementBit::Count)) - 1u;
    simpler::tmr::CorePublication core_publications_{};
    std::atomic<int32_t> retirement_error_{0};
    // Count of active workers clean-invalidated and published RELEASED in this run.
    alignas(64) std::atomic<int32_t> released_clean_count_{0};

    // Cooperative 4x18 teardown constants for decoupled 4-thread / 72-core runs.
    // Bits 0..2 publish scheduler readiness to donate cores [18..23]; bit 3 is
    // set by the orchestrator on abort so handoff linearizes without orphans.
    static constexpr int32_t kOrchAssistThreads = 4;
    static constexpr int32_t kOrchAssistSchedThreads = 3;
    static constexpr int32_t kOrchAssistCoresPerSched = 24;
    static constexpr int32_t kOrchAssistSchedOwnCores = 18;
    static constexpr int32_t kOrchAssistDonatedCores = kOrchAssistCoresPerSched - kOrchAssistSchedOwnCores;
    static constexpr uint32_t kOrchAssistAllSchedMask = (1u << kOrchAssistSchedThreads) - 1u;
    static constexpr uint32_t kOrchAssistAbortedBit = 1u << kOrchAssistSchedThreads;

    alignas(64) std::atomic<uint32_t> sched_retire_ready_mask_{0};
    bool orch_retire_assist_{false};
    // The active callable's registration-owned object-address table and the
    // number of entries it holds, both bound from the descriptor in the cold
    // path. The table is in the callable's registration block, not in the
    // descriptor, so the length is the only bound available here: an index past
    // it is unmapped rather than in-range-and-zero.
    uint64_t *func_id_to_addr_{nullptr};
    uint32_t func_id_to_addr_count_{0};

    // --- Thread/core configuration ---
    int32_t active_sched_threads_{0};
    int32_t sched_thread_num_{0};
    int32_t aicpu_thread_num_{0};
    int32_t cores_total_num_{0};

    // Cluster-ordered worker_id lists, populated by post_handshake_init().
    int32_t aic_worker_ids_[RUNTIME_MAX_WORKER]{};
    int32_t aiv_worker_ids_[RUNTIME_MAX_WORKER]{};
    int32_t aic_count_{0};
    int32_t aiv_count_{0};

    // Compact per-core CoreType, packed contiguously (~2 cache lines total) so
    // post_handshake_init's ordered discovery scan reads it instead of taking a
    // per-core volatile GM load from the 64B-aligned Handshake struct. Filled by
    // each handshake thread for its own [lo,hi) slice during the parallel sweep.
    uint8_t core_type_compact_[RUNTIME_MAX_WORKER]{};

    // Set by any thread whose slice hits an invalid physical_core_id in
    // handshake_partition; checked by the leader in post_handshake_init.
    std::atomic<bool> handshake_failed_{false};

    // Platform AICore-register base array (set by AicpuExecutor before init()).
    uint64_t regs_{0};

#if SIMPLER_DFX
    // PMU profiling: physical core IDs for PMU MMIO base resolution.
    // Separate storage because CoreExecState's 64-byte budget has no room for
    // physical_core_id when SIMPLER_DFX=1.
    uint32_t physical_core_ids_[RUNTIME_MAX_WORKER]{};
#endif

    // =========================================================================
    // Core management (scheduler_cold_path.cpp)
    // =========================================================================

    // Assign discovered cores (cluster = 1 AIC + 2 AIV) round-robin across scheduler threads.
    bool assign_cores_to_threads();

    // Publish fatal state before completion, then elect one thread to broadcast
    // exit to every handshake'd core. Idempotent.
    ShutdownPath reserve_shutdown_path(ShutdownPath path);
    bool latch_timeout_error(SharedMemoryHeader *header, int32_t thread_idx);
    bool begin_emergency_shutdown(int32_t thread_idx);
#if SIMPLER_DFX
    void dump_timeout_outputs(int32_t thread_idx);
#endif
    // Request the named cores; an unpublished core is retired by its publisher.
    // The second-bit winner alone reads execution state and manages the window.
    int32_t retire_cores(Runtime *runtime, const int32_t *core_ids, int32_t core_num, bool wave_close = false);
    void publish_retirement_cores(Runtime *runtime, const int32_t *core_ids, int32_t core_num);
    void publish_all_retirement_cores(Runtime *runtime);
    void publish_retirement_group(Runtime *runtime, int32_t owner_thread);
    int32_t retire_claimed_cores(Runtime *runtime, const int32_t *core_ids, int32_t core_num, bool wave_close = false);
    int32_t retire_all_cores(Runtime *runtime);
    int32_t assist_retire_donated_cores(Runtime *runtime);
    int32_t retire_donated_batch(Runtime *runtime, uint32_t mask, uint32_t &adopted_mask, bool wave_close);
    __attribute__((noinline, cold)) void handle_assist_abort(Runtime *runtime, uint32_t &adopted_mask, int32_t &rc);
    bool is_aborting_shutdown() const;
    bool can_use_wave_close() const;
    void emergency_shutdown(
        Runtime *runtime, int32_t thread_idx = -1, int32_t idle_iterations = 0, int32_t last_progress = 0
    );
    static void poll_peer_cancellation(int32_t thread_idx, SharedMemoryHeader *header);

    // =========================================================================
    // Dispatch (scheduler_dispatch.cpp)
    // =========================================================================

    static const char *shape_name(ResourceShape shape);

    // Lower-case rendering of SubtaskSlot, used by dispatch and stall logs.
    // Kept lower-case to match the `kernels=[aic:N aiv0:N aiv1:N]` field
    // convention already established in the stall log family.
    static inline const char *subslot_name(SubtaskSlot s) {
        switch (s) {
        case SubtaskSlot::AIC:
            return "aic";
        case SubtaskSlot::AIV0:
            return "aiv0";
        case SubtaskSlot::AIV1:
            return "aiv1";
        }
        return "?";
    }

    int pop_ready_tasks_batch(
        ChipReadyQueue *queues, ResourceShape shape, int32_t thread_idx, CapturedReadySlot *out, int max_count
    );

    void build_payload(
        DispatchPayload &dispatch_payload, ChipTaskSlotState &slot_state, SubtaskSlot subslot, int32_t block_idx,
        bool force_gate
    );

    // Batched-dispatch primitives. prepare_* builds the payload and per-core
    // state; publish_* issues the MMIO register write. Callers must wmb()
    // between the prepare batch and the publish batch, then sample
    // get_sys_cnt_aicpu() once and pass it to publish_* for every handle.
    //
    // dispatch_timestamp_slot points to the CoreExecState slot
    // (pending_dispatch_timestamp / running_dispatch_timestamp) selected at
    // prepare time, or nullptr when chip swimlane is below SCHEDULE_TIMING and no
    // dispatch timestamp is being recorded.
    struct PublishHandle {
        uint64_t reg_addr;
        uint32_t reg_task_id;
        int32_t core_id;
        uint64_t *dispatch_timestamp_slot;
        int32_t task_timing_slot;  // TASK_TIMING_SLOT_NONE unless the task is tagged
    };

    PublishHandle prepare_subtask_to_core(
        int32_t thread_idx, int32_t core_offset, ChipTaskSlotState &slot_state, SubtaskSlot subslot, bool to_pending,
        int32_t block_idx, bool force_gate
    );

    inline bool publish_task_batch(
        const PublishHandle *handles, int count, uint64_t dispatch_ts, int32_t thread_idx, uint64_t *staged = nullptr,
        bool update_idle_hint = true
    ) {
        simpler::tmr::CorePublication::CoreMask cores{};
        static_assert(sizeof(cores) == sizeof(uint64_t) * EARLY_DISPATCH_CORE_MASK_WORDS);
        for (int i = 0; i < count; ++i) {
            const int core = handles[i].core_id;
            cores[core / 64] |= 1ULL << (core % 64);
        }
        const bool published = core_publications_.publish_batch(thread_idx, cores, [&] {
            for (int i = 0; i < count; ++i) {
                const auto &h = handles[i];
                if (h.dispatch_timestamp_slot != nullptr) *h.dispatch_timestamp_slot = dispatch_ts;
                if (h.task_timing_slot != TASK_TIMING_SLOT_NONE) {
                    aicpu_task_timing_dispatch(h.task_timing_slot, thread_idx);
                }
                write_reg(h.reg_addr, RegId::DATA_MAIN_BASE, static_cast<uint64_t>(h.reg_task_id));
                if (staged != nullptr) {
                    auto &doorbell = sched_->early_dispatch_doorbell_table[h.core_id];
                    doorbell.addr = h.reg_addr;
                    doorbell.token = h.reg_task_id;
                }
            }
            if (staged != nullptr) {
                for (int w = 0; w < EARLY_DISPATCH_CORE_MASK_WORDS; ++w)
                    staged[w] |= cores[w];
            }
        });
        if (update_idle_hint) publish_idle_cores(thread_idx);
        return published;
    }

    // Prefetch the cold per-core structures the next block's prepare touches.
    // Ordering is load-bearing: issue the STALLING LOAD first — CoreExecState,
    // read by dispatch_seq++ whose value feeds reg_task_id -> buf_idx -> the whole
    // dispatch — for every core of the block, BEFORE the store-target prefetches.
    // MSHRs saturate (a MIX block warms 3 cores); issuing the read prefetches
    // first keeps them from being the ones dropped. The dispatch-buffer writes
    // still get prefetched (measured to help ~30% on this shallow-store-buffer
    // control core), just after the reads. rw=1 on CoreExecState (read AND
    // written) gives Exclusive, serving both without a Shared->Exclusive upgrade.
    inline void prefetch_block_dst(int32_t thread_idx, int32_t core_offset, bool is_mix) {
        CoreTracker &tracker = core_trackers_[thread_idx];
        int32_t cids[3] = {};
        int32_t nc = 0;
        if (is_mix) {
            cids[nc++] = tracker.get_core_id_by_offset(tracker.get_aic_core_offset(core_offset));
            cids[nc++] = tracker.get_core_id_by_offset(tracker.get_aiv0_core_offset(core_offset));
            cids[nc++] = tracker.get_core_id_by_offset(tracker.get_aiv1_core_offset(core_offset));
        } else {
            cids[nc++] = tracker.get_core_id_by_offset(core_offset);
        }
        // Stalling loads first.
        for (int32_t i = 0; i < nc; i++)
            __builtin_prefetch(&core_exec_states_[cids[i]], 1, 3);
        // Store targets after (dispatch buffer CL0 control + CL1 args, both bufs).
        for (int32_t i = 0; i < nc; i++) {
            for (int32_t buf = 0; buf < 2; buf++) {
                const char *dp = reinterpret_cast<const char *>(&payload_per_core_[cids[i]][buf]);
                __builtin_prefetch(dp, 1, 3);
                __builtin_prefetch(dp + 64, 1, 3);
            }
        }
    }

    // Fan out one block's subtasks (1 for AIC/AIV, 1-3 for MIX) into the
    // caller-supplied handles buffer. Returns the number of handles written.
    int prepare_block_for_dispatch(
        int32_t thread_idx, int32_t core_offset, ChipTaskSlotState &slot_state, ResourceShape shape, bool to_pending,
        int32_t block_idx, PublishHandle *out_handles, bool force_gate = false
    );

    bool requeue_ready_tasks(
        int32_t thread_idx, ChipReadyQueue &queue, const CapturedReadySlot *entries, int count, ResourceShape shape
    );

    enum class MixPriority : uint8_t { ReadySync, Ready, Early };
    LaneMask unreserved_mix_lanes(MixPriority priority, LaneMask &observed) const;

    void dispatch_shape(
        int32_t thread_idx, ChipReadyQueue *disp_queues, ResourceShape shape, CoreTracker::DispatchPhase phase,
        CoreTracker &tracker, bool &stop_dispatch, bool &made_progress, bool &try_pushed, MixPriority priority,
        LaneMask &observed
    );

    // Early dispatch requires PMU off, a free local slot, an open sync
    // gate and empty ready queues for both sync and regular work.
    // A speculative block occupies a running or pending slot with a
    // nonzero src_payload until its producer releases the doorbell.
    // An early sync cohort also waits for all of its cores to reach
    // running slots. Local staging reports progress to the loop and
    // contributes its block count to the EarlyDispatch event.
    int32_t try_early_dispatch(
        int32_t thread_idx, CoreTracker &tracker, bool pmu_active, bool &made_progress, bool &try_pushed
    );

    // Stage the already-claimed range [start, start+count) of consumer `c` onto
    // thread_idx's idle (RUNNING slot) then pending (gated-pending, promote-on-FIN)
    // cores from the provided free-core sets. The caller claims next_block_idx and
    // re-pushes `c` BEFORE calling, so this expensive prepare+publish runs
    // concurrently with peers (mirrors the normal SPMD dispatch path). Returns the
    // number of blocks staged.
    int32_t stage_consumer_blocks(
        int32_t thread_idx, ChipTaskSlotState *c, ResourceShape shape, int32_t start, int32_t count,
        CoreTracker::BitStates &idle, CoreTracker::BitStates &pend
    );

    // Early-dispatch analog of dispatch_shape: drain early_dispatch_queues[shape] and
    // pre-stage claimed block ranges onto this thread's free cores of `shape` for the
    // given phase (IDLE -> onto idle cores in the RUNNING slot; PENDING -> onto a
    // running core's gated pending slot). Pop is sized to the shape's capacity exactly
    // as dispatch_shape sizes normal dispatch. Returns the number of blocks staged.
    int32_t
    early_dispatch_shape(int32_t thread_idx, ResourceShape shape, CoreTracker::DispatchPhase phase, LaneMask &observed);

    // Ready sync_start precedes regular ready work. Each pure placement samples
    // the applicable MIX priority prefix and retains observed demand for this pass.
    void dispatch_ready_tasks(
        int32_t thread_idx, CoreTracker &tracker, bool pmu_active, bool &made_progress, bool &try_pushed
    );

    // Shared MIX/idle/pending order. Pure stages filter physical lanes in their
    // leaf queries; residual_mix() refreshes the prefix for peer-idle hints.
    template <typename StageFn, typename ResidualMixFn>
    void run_staging_order(int32_t thread_idx, bool pmu_active, StageFn &&stage, ResidualMixFn &&residual_mix);

    // Recompute after batches that can occupy or release idle cores (including MIX PENDING).
    void publish_idle_cores(int32_t thread_idx) {
        if (active_sched_threads_ > 1) idle_core_hints_[thread_idx].publish(core_trackers_[thread_idx]);
    }

    bool has_idle_in_other_threads(int32_t self_thread_idx, ResourceShape shape) const;

    // =========================================================================
    // Completion & drain (scheduler_completion.cpp)
    // =========================================================================

    static SlotTransition decide_slot_transition(
        int32_t reg_task_id, int32_t reg_state, int32_t running_id, int32_t pending_id, bool pending_gated = false
    );

    LoopAction complete_slot_task(
        ChipTaskSlotState &slot_state, int32_t expected_reg_task_id, SubtaskSlot subslot, int32_t thread_idx,
        int32_t core_id, Handshake *hank, int32_t &completed_this_turn,
        ChipTaskSlotState *deferred_release_slot_states[], int32_t &deferred_release_count
#if SIMPLER_DFX
        ,
        uint64_t dispatch_ts, uint64_t finish_ts
#endif
    );

    static void promote_pending_to_running(CoreExecState &core);
    static void clear_running_slot(CoreExecState &core);

    LoopAction check_running_cores_for_completion(
        int32_t thread_idx, Handshake *hank, int32_t &completed_this_turn, int32_t &cur_thread_completed,
        bool &made_progress, ChipTaskSlotState *deferred_release_slot_states[], int32_t &deferred_release_count
    );

    enum class ReadyWaveState : uint8_t { Idle, Collecting, Publishing, Fallback };
    // A logical block count fits in int16_t and cannot alias the ready gate.
    static constexpr int32_t READY_SS_GATE = INT32_MAX;
    static constexpr uint64_t READY_WAVE_OFFER_COMMITTED = uint64_t{1} << 63;
    static constexpr uint64_t READY_WAVE_OFFER_FALLBACK = uint64_t{1} << 62;
    static constexpr int32_t READY_WAVE_OFFER_BITS = 8;
    static constexpr uint64_t READY_WAVE_OFFER_MASK = (uint64_t{1} << READY_WAVE_OFFER_BITS) - 1;
    static constexpr int32_t READY_WAVE_IDLE_SPIN_LIMIT = 256;
    static_assert(MAX_AICPU_THREADS <= 7, "64-bit offer word fits up to 7 owners plus 2 status bits");
    // Zero means the owner has not left its dispatch pass. One encodes an empty offer.
    static_assert(CoreTracker::MAX_CORE_PER_THREAD + 1 <= READY_WAVE_OFFER_MASK);

    struct alignas(64) ReadyWaveDesc {
        int32_t block_num{0};
        ResourceShape shape{ResourceShape::MIX};
        LaneMask lanes{};
        bool can_handoff{false};
        bool deferred_mix_pop{false};
        int32_t slice_first[MAX_AICPU_THREADS]{};
        int32_t slice_count[MAX_AICPU_THREADS]{};
        std::atomic<uint64_t> offer{0};
        std::atomic<int32_t> remaining{0};
        std::atomic<ReadyWaveState> state{ReadyWaveState::Idle};

        void reset() {
            block_num = 0;
            shape = ResourceShape::MIX;
            lanes = LaneMask::none();
            can_handoff = false;
            deferred_mix_pop = false;
            for (int i = 0; i < MAX_AICPU_THREADS; ++i) {
                slice_first[i] = 0;
                slice_count[i] = 0;
            }
            offer.store(0, std::memory_order_relaxed);
            remaining.store(0, std::memory_order_relaxed);
            state.store(ReadyWaveState::Idle, std::memory_order_release);
        }
    };
    struct alignas(64) ReadyWaveLocal {
        uint64_t gen{0};
        uint64_t published_gen{0};
        uint64_t gated_checked_gen{0};
        int32_t offered{-1};
        CoreTracker::BitStates frozen_slots{};
    };
    ReadyWaveDesc ready_wave_{};
    ReadyWaveLocal ready_wave_local_[MAX_AICPU_THREADS]{};

    __attribute__((visibility("hidden"))) CoreTracker::BitStates
    compute_local_ready_slots(int32_t owner, ResourceShape shape, LaneMask lanes) const;
    __attribute__((visibility("hidden"))) bool has_local_gated_work(int32_t owner) const;
    __attribute__((visibility("hidden"))) bool
    enter_ready_drain(int32_t owner, ChipTaskSlotState *slot_state, int32_t block_num);
    __attribute__((visibility("hidden"))) bool
    dispatch_ready_sync_mix(int32_t owner, CoreTracker &tracker, bool &made_progress, bool &try_pushed);
    __attribute__((visibility("hidden"))) void
    install_ready_drain(int32_t owner, ChipTaskSlotState *slot_state, int32_t block_num, bool defer_mix_pop = false);
    __attribute__((visibility("hidden"))) void pop_reserved_mix(int32_t owner, ChipTaskSlotState *slot);
    __attribute__((visibility("hidden"))) int32_t publish_ready_wave_slice(
        int32_t owner, ChipTaskSlotState &slot, ResourceShape shape, int32_t first, int32_t count,
        CoreTracker::BitStates slots, bool wave = true
    );
    __attribute__((noinline, visibility("hidden"))) int32_t service_ready_sync_wave(int32_t owner);
    __attribute__((visibility("hidden"))) bool try_handoff_ready_mix(int32_t owner, uint64_t gen);
    bool enter_drain_mode(ChipTaskSlotState *slot_state, int32_t block_num);
    int32_t count_global_available(ResourceShape shape, LaneMask lanes, bool include_pending = false);
    struct SyncStartStageResult {
        int32_t staged_blocks{0};
        int32_t running_cores{0};
        bool retired{false};
    };
    // CAS-claim sync_start block indices and stage them onto THIS thread's own
    // cores. The global drain invokes this in parallel on every scheduler;
    // the local fast path invokes it once after proving this tracker has enough
    // capacity. record_drain_phases keeps local work attributed to EarlyDispatch.
    SyncStartStageResult stage_sync_start_cores(
        ChipTaskSlotState *slot_state, int32_t block_num, int32_t thread_idx, bool gated, bool record_drain_phases
    );
    // out_stage_wall_cycles (profiling only): cycles this thread spent in stage_sync_start_cores
    // (prepare + publish), set ONLY on threads that actually staged. Lets the caller isolate
    // the pure stage wall from the ack-barrier + finalize spans in the Drain bar.
    // Return the blocks staged by this owner in this attempt. The next
    // drain can already be armed when a follower returns to the loop.
    int32_t handle_drain_mode(int32_t thread_idx, uint64_t *out_stage_wall_cycles = nullptr);

    // =========================================================================
    // Cold path: exit checks, stall diagnostics, profiling
    // =========================================================================

    __attribute__((noinline, cold)) LoopAction
    handle_orchestrator_exit(int32_t thread_idx, SharedMemoryHeader *header, Runtime *runtime, int32_t &task_count);

    __attribute__((noinline, cold)) LoopAction
    check_idle_fatal_error(int32_t thread_idx, SharedMemoryHeader *header, Runtime *runtime);

    struct IdleWatchdog {
        uint64_t timeout_cycles{SCHEDULER_TIMEOUT_CYCLES};
        uint64_t last_progress_ts{0};
#if SIMPLER_DFX
        uint64_t sched_start_ts{0};
#endif
        int32_t idle_iterations{0};
        int32_t timeout_rc{0};
        bool stall_warning_reported{false};
        bool idle_reported{false};
    };

    __attribute__((noinline)) bool check_idle_timeout(
        int32_t thread_idx, SharedMemoryHeader *header, Runtime *runtime, int32_t task_count,
        int32_t last_progress_count, IdleWatchdog &watchdog
    );

    __attribute__((noinline, cold)) void
    log_stall_diagnostics(int32_t thread_idx, int32_t idle_iterations, StallDumpReport report);

    // Called only by the owner, while its dispatch/completion path is paused.
    __attribute__((noinline, cold)) void log_owned_dispatch_records(int32_t thread_idx, StallDumpReport report);

    __attribute__((noinline, cold)) void log_shutdown_stall_snapshot(
        int32_t trigger_thread_idx, int32_t trigger_idle_iterations, int32_t trigger_last_progress_count,
        const char *reason
    );

    // Evaluated only after the idle budget expires.
    bool should_latch_timeout(int32_t thread_idx, int32_t task_count);

    // Only the caller owns a stable dispatch view. Supplying the iteration also emits TASK/SUMMARY.
    __attribute__((noinline, cold)) StallClassification
    classify_stall_reason(int32_t thread_idx, int32_t idle_iterations = -1, int32_t last_progress_count = 0) const;

    void retire_after_failure(Runtime *runtime, int32_t thread_idx, const simpler::tmr::Failure &failure);
    __attribute__((noinline, cold)) int32_t handle_timeout_exit(
        int32_t thread_idx, SharedMemoryHeader *header, Runtime *runtime, int32_t idle_iterations,
        int32_t last_progress_count
#if SIMPLER_DFX
        ,
        uint64_t sched_start_ts
#endif
    );

#if SIMPLER_DFX
    __attribute__((noinline, cold)) void log_chip_swimlane_summary(int32_t thread_idx, int32_t cur_thread_completed);
#endif

    // =========================================================================
    // Small inline helpers
    // =========================================================================

    uint64_t get_function_bin_addr(int func_id) const {
        if (!func_id_to_addr_ || func_id < 0 || static_cast<uint32_t>(func_id) >= func_id_to_addr_count_) {
            LOG_ERROR("func_id=%d is out of range [0, %u) or the table is unbound", func_id, func_id_to_addr_count_);
            return 0;
        }
        return func_id_to_addr_[func_id];
    }
};
