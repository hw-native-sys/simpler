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

#include "scheduler/scheduler.h"
#include "tensormap_and_ringbuffer/scheduler_failure.h"
#include "tensormap_and_ringbuffer/scheduler_timeout.h"

#include "aicore_completion_mailbox.h"

// runtime.h pulls in Handshake, which this header only forward-declares.
// RUNTIME_MAX_WORKER derives from the same platform core count in both headers.
#ifndef RUNTIME_MAX_WORKER
#define RUNTIME_MAX_WORKER PLATFORM_MAX_CORES
#endif

static_assert(ChipReadyQueue::kMaxBatch == CoreTracker::MAX_CLUSTERS * PLATFORM_CORES_PER_BLOCKDIM);
static_assert(
    CHIP_READY_QUEUE_SIZE + PLATFORM_MAX_AICPU_THREADS * CoreTracker::MAX_CLUSTERS * 3 <= LaneDemandCounter::kMaxCount
);
static_assert(
    CHIP_EARLY_DISPATCH_QUEUE_SIZE + PLATFORM_MAX_AICPU_THREADS * CoreTracker::MAX_CLUSTERS * 3 <=
    LaneDemandCounter::kMaxCount
);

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
    friend class SchedulerRetirementTestPeer;
    friend class SchedulerDispatchTestPeer;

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
    // its own CoreTracker + per-core sub_block_id for the clusters it owns, right
    // after handshaking them — no all-thread barrier or leader post_handshake_init.
    void assign_own_clusters(int32_t tidx);
    // Latch completion + shutdown cores on a handshake failure seen without the
    // barrier (non-DFX path). Idempotent.
    void abort_and_shutdown(Runtime *runtime);
    // The DFX leader publishes the core mapping and initializes profiling
    // after all scheduler threads have finished assigning cores.
    void post_handshake_profiling_init(Runtime *runtime);
    int32_t retirement_error() const { return retirement_error_.load(std::memory_order_acquire); }
    bool handshake_failed() const { return handshake_failed_.load(std::memory_order_acquire); }
    // Leader-only, after the handshake barrier: build worker-id lists, assign
    // cores, and initialize profiling subsystems and payloads.
    int32_t post_handshake_init(Runtime *runtime);

    // Reset per-run scheduler state and bindings.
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

    // Shutdown AICore registers for this thread's assigned cores.
    // Also runs PMU finalize (SIMPLER_DFX) before deinit when enabled.
    // Orchestrator threads (core_trackers_[thread_idx].core_num() == 0) are a no-op.
    int32_t shutdown(int32_t thread_idx);

    bool snapshot_retired_core_swimlane(const Runtime &runtime) const;
    void checkpoint_core_swimlane_partition(int32_t thread_idx) const;

    // Claim each core independently; requests for unpublished cores stay pending.
    int32_t retire_cores(const int32_t *core_ids, int32_t core_num);

    // Request every core before retiring the ready winners in one platform batch.
    int32_t retire_all_cores();

    // Run all post-orchestration scheduler bookkeeping:
    //  - stores the final task count supplied by the orchestrator
    //  - folds inline_completed_tasks into completed_tasks_
    //  - flips orchestrator_done_ once no more tasks can be submitted
    //  - triggers core transition, or emergency_shutdown on fatal error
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
    // =========================================================================
    // State
    // =========================================================================

    // --- Scheduler binding & per-core runtime state ---
    alignas(64) SchedulerState *sched_{nullptr};
    RuntimeContext *rt_{nullptr};

    // Per-core execution state, indexed by core_id (= worker_id)
    alignas(128) CoreExecState core_exec_states_[RUNTIME_MAX_WORKER];

    // Cluster-ordered core trackers, one per scheduler thread
    // Align per-thread 512B (4 x 128B) trackers to 128B L2 boundaries to avoid cross-thread sharing.
    alignas(128) CoreTracker core_trackers_[MAX_AICPU_THREADS];
    static_assert(sizeof(CoreTracker) % 128 == 0);
    IdleCoreHint idle_core_hints_[MAX_AICPU_THREADS];

    // Per-owner scratch: dummy, normal and early staging calls do not overlap.
    // Every pop fills the handle prefix it consumes; early pops also fill the
    // matching TaskId snapshots. Value initialization occurs at context construction.
    struct alignas(128) DispatchBatchScratch {
        LaneTaggedSlot batch[CoreTracker::MAX_CLUSTERS * 3];
        TaskId task_id_snapshots[CoreTracker::MAX_CLUSTERS * 3];
    };
    static_assert(sizeof(DispatchBatchScratch) % 128 == 0);
    // 128B-aligned per-thread scratch past the 64B-aligned idle_core_hints_ array.
    DispatchBatchScratch dispatch_batches_[MAX_AICPU_THREADS];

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
    std::atomic<int32_t> completed_tasks_{0};
    IdleDeadlines idle_deadlines_;
    // Only on_orchestration_done publishes the final count. Readers must
    // acquire orchestrator_done_ before using it, including for an empty run.
    int32_t total_tasks_{0};
    // Device orchestration: set when orchestration exits and no more tasks can
    // be submitted; schedulers poll it.
    std::atomic<bool> orchestrator_done_{false};
    std::atomic<bool> completed_{false};
    // Published before completed_, so a thread that observes completion also
    // observes this and cannot enter the healthy shutdown path for a fatal run.
    std::atomic<bool> fatal_shutdown_started_{false};
    // Both participants modify each core's atomic byte: the operation that sees
    // the other bit alone owns retirement. READY publishes initialization;
    // REQUESTED can arrive before initialization without consuming an empty set.
    static constexpr uint8_t RETIREMENT_READY = 1;
    static constexpr uint8_t RETIREMENT_REQUESTED = 2;
    simpler::tmr::CorePublication core_publications_{};
    std::atomic<int32_t> retirement_error_{0};
    uint8_t retirement_state_[PLATFORM_MAX_CORES]{};
    Handshake *worker_reports_{nullptr};
    AicoreTeardownControl *teardown_gates_{nullptr};
    bool retirement_blocked_layout_{false};
    bool retirement_unassigned_{false};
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

#if SIMPLER_DFX
    // Dispatch timestamps occupy the last 16 bytes of the 64-byte CoreExecState.
    // The handshake stores physical IDs separately for PMU and Core Swimlane.
    uint32_t physical_core_ids_[RUNTIME_MAX_WORKER]{};
#endif

    // Platform AICore-register base array (set by AicpuExecutor before init()).
    uint64_t regs_{0};

    // =========================================================================
    // Core management (scheduler_cold_path.cpp)
    // =========================================================================

    uint32_t physical_core_id(int32_t worker) const {
#if SIMPLER_DFX
        return physical_core_ids_[worker];
#else
        return core_exec_states_[worker].physical_core_id;
#endif
    }

    // Assign discovered cores (cluster = 1 AIC + 2 AIV) round-robin across scheduler threads.
    bool assign_cores_to_threads();

    // Emergency shutdown: broadcast exit signal to every handshake'd core and
    // deinit their AICore register blocks. Idempotent.
    void log_fatal_shutdown(int32_t thread_idx, const simpler::tmr::SharedFailure *shared);

    void emergency_shutdown(Runtime *runtime);

    // Elect exactly one thread to drive the emergency retirement. Returns true
    // to the elected caller only; publishes the fatal flag before the
    // completion latch.
    bool begin_emergency_shutdown();
    void signal_emergency_shutdown(Runtime *runtime);
    void publish_retirement_group(int32_t owner_thread);
    int32_t retirement_group_ids(int32_t owner_thread, int32_t *ids);
    int32_t retire_claimed_cores(const int32_t *core_ids, int32_t core_num);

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
        ChipReadyQueue *queues, ResourceShape shape, int32_t thread_idx, LaneTaggedSlot *out, int max_count
    );

    void build_payload(
        DispatchPayload &dispatch_payload, ChipTaskSlotState &slot_state, SubtaskSlot subslot, int32_t block_idx,
        bool force_gate = false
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
        int32_t block_idx, bool force_gate = false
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

    // Fan out one block's subtasks (1 for AIC/AIV, 1-3 for MIX) into the
    // caller-supplied handles buffer. Returns the number of handles written.
    int prepare_block_for_dispatch(
        int32_t thread_idx, int32_t core_offset, ChipTaskSlotState &slot_state, ResourceShape shape, bool to_pending,
        int32_t block_idx, PublishHandle *out_handles, bool force_gate = false
    );

    void dispatch_shape(
        int32_t thread_idx, ChipReadyQueue *disp_queues, ResourceShape shape, CoreTracker::DispatchPhase phase,
        CoreTracker &tracker, bool &stop_dispatch, bool &made_progress, bool &try_pushed,
        LaneMask reserved_lanes = LaneMask::none()
    );

    // MIX dispatch precedes AIC/AIV in each phase. Queued MIX masks reserve
    // their physical lanes; independent work can use the remaining lanes.
    void dispatch_ready_tasks(
        int32_t thread_idx, CoreTracker &tracker, bool pmu_active, bool &made_progress, bool &try_pushed
    );

    // Shared staging order for both dispatch sources (normal ready + speculative early):
    // MIX strict priority, IDLE stage before PENDING stage, cross-thread idle gating
    // (MIX-IDLE ▶ c/v-IDLE ▶ MIX-PEND ▶ c/v-PEND). `stage(shape, phase, mask)` stages that
    // shape+phase bucket for the source and returns true to STOP the pass (normal returns
    // true when it enters drain mode; early always returns false). `residual_mix()` reports
    // the union of physical lanes reserved by queued MIX work for this source.
    // IDLE runs under PMU; PENDING is withheld under PMU.
    template <typename StageFn, typename ResidualMixFn>
    void run_staging_order(int32_t thread_idx, bool pmu_active, StageFn &&stage, ResidualMixFn &&residual_mix);

    // Phase 4b: early-dispatch onto spare cores after normal dispatch.
    int32_t try_early_dispatch(
        int32_t thread_idx, CoreTracker &tracker, bool pmu_active, bool &made_progress, bool &try_pushed
    );
    int32_t stage_consumer_blocks(
        int32_t thread_idx, ChipTaskSlotState *c, ResourceShape shape, int32_t start, int32_t count,
        CoreTracker::BitStates &idle, CoreTracker::BitStates &pend
    );
    int32_t early_dispatch_shape(
        int32_t thread_idx, ResourceShape shape, CoreTracker::DispatchPhase phase,
        LaneMask reserved_lanes = LaneMask::none()
    );

    // Only the owning thread may mutate its tracker, before its drain ACK.
    void dispatch_spare_aiv_before_drain(
        int32_t thread_idx, CoreTracker &tracker, bool pmu_active, bool &made_progress, bool &try_pushed
    );

    // Recompute after batches that can occupy or release idle cores (including MIX PENDING).
    void publish_idle_cores(int32_t thread_idx) {
        if (active_sched_threads_ > 1) idle_core_hints_[thread_idx].publish(core_trackers_[thread_idx]);
    }

    bool has_idle_in_other_threads(int32_t self_thread_idx, ResourceShape shape) const;

    // Priority snapshots may interleave with other owners' enqueue/pop/claim.
    LaneMask residual_mix_lanes() const {
        return sched_->ready_queues[static_cast<int32_t>(ResourceShape::MIX)].reserved_mix_lanes();
    }

    LaneMask residual_sync_mix_lanes() const {
        return sched_->ready_sync_queues[static_cast<int32_t>(ResourceShape::MIX)].reserved_mix_lanes();
    }

    LaneMask residual_early_mix_lanes() const {
        return sched_->early_dispatch_queues[static_cast<int32_t>(ResourceShape::MIX)].reserved_mix_lanes();
    }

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

    bool enter_drain_mode(ChipTaskSlotState *slot_state, int32_t block_num);
    int32_t count_global_available(ResourceShape shape, LaneMask lanes, bool include_pending = false);
    struct SyncStartStageResult {
        int32_t staged_blocks{0};
        int32_t running_cores{0};
        bool retired{false};
    };
    SyncStartStageResult stage_sync_start_cores(
        ChipTaskSlotState *slot_state, int32_t block_num, int32_t thread_idx, bool gated, bool record_drain_phases
    );
    // Return the blocks staged by this owner in this attempt. The next
    // drain can already be armed when a follower returns to the loop.
    int32_t handle_drain_mode(int32_t thread_idx, uint64_t *out_stage_wall_cycles = nullptr);

    // =========================================================================
    // Cold path: exit checks, stall diagnostics, profiling
    // =========================================================================

    __attribute__((noinline, cold)) LoopAction
    handle_orchestrator_exit(int32_t thread_idx, SharedMemoryHeader *header, Runtime *runtime, int32_t &task_count);

    // idle_iterations / last_progress_count feed the post-mortem this emits
    // when it is the one to latch the run's end; the pre-dispatch caller has
    // no idle counters of its own and samples the current completion count.
    __attribute__((noinline, cold)) LoopAction check_idle_fatal_error(
        int32_t thread_idx, SharedMemoryHeader *header, Runtime *runtime, int32_t idle_iterations = 0,
        int32_t last_progress_count = -1
    );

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
    void record_progress_timeout(int32_t thread_idx, SharedMemoryHeader *header, int32_t idle_iterations);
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
