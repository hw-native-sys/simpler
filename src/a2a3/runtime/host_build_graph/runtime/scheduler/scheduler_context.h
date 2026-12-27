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

#include "graph_image_view.h"
#include "assert_compat.h"
#include "aicpu/device_phase_aicpu.h"
#include "aicpu/platform_regs.h"
#include "common/chip_swimlane_profiling.h"
#include "common/idle_core_hint.h"
#include "common/platform_config.h"
#include "common/unified_log.h"
#include "scheduler_types.h"
#include "common/hbg_thread_plan.h"
#include "graph_materializer.h"

#include "scheduler/scheduler.h"

#include "dispatch_payload.h"

// runtime.h cannot be included here — it pulls in Handshake, which this header
// only forward-declares. RUNTIME_MAX_WORKER therefore reaches the same platform
// core count runtime.h defines it from, so both spellings carry one value.
#ifndef RUNTIME_MAX_WORKER
#define RUNTIME_MAX_WORKER PLATFORM_MAX_CORES
#endif

// Forward declarations — avoid pulling in full headers for pointer/reference params.
class Runtime;
struct Handshake;
struct RuntimeContext;

// SPSC ring carrying completed-but-unresolved task slots from one scheduler (S)
// thread to the dedicated resolution (P) thread. Whole-graph-resident hbg never
// reclaims a slot, so the queued ChipTaskSlotState* stays valid until P reads it.
// Single producer (the owning S thread) / single consumer (P): plain
// acquire/release on head/tail, no CAS. Graph body completions can outnumber
// the submitted outer tasks used to size the queue. On a full ring the
// producer waits for a free cell or for the resolution thread to stop.
struct CompletedTaskQueue {
    ChipTaskSlotState **buf{nullptr};
    uint64_t cap{0};
    uint64_t mask{0};
    alignas(64) std::atomic<uint64_t> head{0};  // consumer (P) cursor
    alignas(64) std::atomic<uint64_t> tail{0};  // producer (S) cursor

    // S owns the running deadline. When its last core returns to idle the
    // timestamp publishes all completions, including partial wide tasks
    // that did not send P a message. All threads use the same device clock.
    static constexpr uint64_t kRunning = UINT64_MAX;
    alignas(64) std::atomic<uint64_t> idle_since{0};

    void init(uint64_t capacity_pow2) {
        idle_since.store(0, std::memory_order_relaxed);
        debug_assert(capacity_pow2 != 0 && (capacity_pow2 & (capacity_pow2 - 1)) == 0);
        cap = capacity_pow2;
        mask = capacity_pow2 - 1;
        buf = new ChipTaskSlotState *[capacity_pow2];
        head.store(0, std::memory_order_relaxed);
        tail.store(0, std::memory_order_relaxed);
    }
    void destroy() {
        delete[] buf;
        buf = nullptr;
    }
    // Producer (S). On a full queue, P may have stopped consuming after a fatal error.
    bool push(ChipTaskSlotState *s, const std::atomic<bool> &stopped) {
        uint64_t t = tail.load(std::memory_order_relaxed);
        while (t - head.load(std::memory_order_acquire) >= cap) {
            if (stopped.load(std::memory_order_acquire)) return false;
            SPIN_WAIT_HINT();
        }
        buf[t & mask] = s;
        tail.store(t + 1, std::memory_order_release);
        return true;
    }
    // Consumer (P). Returns nullptr when empty.
    ChipTaskSlotState *pop() {
        uint64_t h = head.load(std::memory_order_relaxed);
        if (h == tail.load(std::memory_order_acquire)) {
            return nullptr;
        }
        ChipTaskSlotState *s = buf[h & mask];
        head.store(h + 1, std::memory_order_release);
        return s;
    }
    uint64_t size() const { return tail.load(std::memory_order_acquire) - head.load(std::memory_order_acquire); }
};

class SchedulerContextTestPeer;

/**
 * SchedulerContext: owns all scheduler-side state and methods.
 *
 * Held as a member of AicpuExecutor (sched_ctx_).  The single public entry
 * point is resolve_and_dispatch(), called once per scheduler thread.
 *
 * All dispatch/completion/drain/cold-path logic is implemented as private
 * member methods, split across three .cpp files by responsibility:
 *   - scheduler_completion.cpp  (completion polling, drain protocol)
 *   - scheduler_cold_path.cpp   (exit checks, stall diagnostics, profiling)
 *   - scheduler_dispatch.cpp    (task dispatch loop and helpers)
 */
class SchedulerContext {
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
    int32_t pre_handshake_init(Runtime *runtime, int32_t aicpu_thread_num, uint64_t regs_base);
    // All threads: handshake this thread's contiguous slice [lo, hi) of cores
    // (partitioned by tidx/nthreads). Each core is touched by exactly one thread.
    void handshake_partition(Runtime *runtime, int32_t tidx, int32_t nthreads);
    // Leader-only, after the handshake barrier: build worker-id lists, assign
    // cores, init profiling subsystems, read task counts, init payloads.
    int32_t post_handshake_init(Runtime *runtime);

    // Reset all SchedulerContext-owned state to its post-construction defaults.
    // Called by AicpuExecutor::deinit() during per-run teardown.
    void deinit();
    int32_t retirement_error() const { return retirement_error_.load(std::memory_order_acquire); }

    // =========================================================================
    // Per-thread execution entry points (called by AicpuExecutor::run)
    // =========================================================================

    int32_t run_thread(Runtime *runtime, int32_t thread_idx) {
        if (thread_idx == thread_plan_.materialization_thread()) return run_materialization_thread(runtime, thread_idx);
        if (thread_idx == thread_plan_.resolution_thread()) return run_resolution_thread(runtime, thread_idx);
        return resolve_and_dispatch(runtime, thread_idx);
    }

    // Main scheduler thread entry: poll completion + dispatch ready tasks.
    int32_t resolve_and_dispatch(Runtime *runtime, int32_t thread_idx);

    // Dedicated resolution (P) thread entry. Owns no cores: drains the
    // per-S CompletedTaskQueues and runs complete_task for each finished task
    // (task_states publish + wake-list drain), making P
    // completion-path producer of ready queues. Owns completed_tasks_ / termination.
    int32_t run_resolution_thread(Runtime *runtime, int32_t thread_idx);
    int32_t run_materialization_thread(Runtime *runtime, int32_t thread_idx) {
        return materializer_.run(*this, runtime, thread_idx);
    }

    // Retire the cores this thread owns, on its way out of resolve_and_dispatch.
    // Threads that own none no-op. Runs before the completion latch, so no
    // run() exit path can leave a worker blocked on its gate.
    int32_t shutdown(int32_t thread_idx, Runtime *runtime);

    // Run all post-attach scheduler bookkeeping, once, on the boot leader:
    //  - publishes core assignments to the perf collector (SIMPLER_DFX)
    //  - latches the host-built task count
    //  - sizes the per-S completed-task queues to it
    //  - folds inline_completed_tasks into completed_tasks_
    // The orchestration this graph came from ran to completion on the host, so
    // there is no orchestrator lifecycle to hook here: the event is the attach.
    void on_graph_attached(RuntimeContext *rt, int32_t thread_idx, int32_t total_tasks);

    // Each P/S owns a stride of outer tasks. Graph body intake is assigned
    // across S alone, independently of M's Host-order publication cursor.
    int32_t intake_tasks(int32_t thread_idx);

    void classify_task(int32_t id, int32_t thread_idx);

    // Bind the RuntimeContext scheduler pointer.
    void bind_runtime(RuntimeContext *rt);

    // =========================================================================
    // State queries / external synchronization points
    // =========================================================================

    int32_t aic_count() const { return aic_count_; }
    int32_t aiv_count() const { return aiv_count_; }
    bool is_completed() const { return completed_.load(std::memory_order_acquire); }

    friend class SchedulerContextTestPeer;
    friend class GraphMaterializer;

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
    struct EarlyStagingScratch {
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
    struct TaskIntake {
        int32_t next_host_task{0};
        int32_t next_graph_task{0};
        GraphExecution *prestage_head{nullptr};
        GraphExecution *prestage_tail{nullptr};
    };
    TaskIntake intake_[MAX_AICPU_THREADS];
    bool has_pending_intake(int32_t thread_idx) const {
        return intake_[thread_idx].prestage_head != nullptr || intake_[thread_idx].next_host_task < total_tasks_ ||
               (thread_plan_.has_graphs && thread_idx < thread_plan_.scheduler_count() &&
                intake_[thread_idx].next_graph_task < total_tasks_);
    }
    std::atomic<int32_t> completed_tasks_{0};
    int32_t total_tasks_{0};
    std::atomic<bool> completed_{false};
    // READY publishes completed initialization, or an opened window on startup
    // failure. REQUESTED retains an exit request before that publication. Only
    // the operation adding the second bit owns the core's window and return gate.
    // Indexed by core id and reset before handshake in each generation.
    static constexpr uint8_t RETIREMENT_READY = 1;
    static constexpr uint8_t RETIREMENT_REQUESTED = 2;
    uint8_t retirement_state_[PLATFORM_MAX_CORES]{};
    std::atomic<int32_t> retirement_error_{0};
    // The active callable's registration-owned object-address table and the
    // number of entries it holds, both bound from the descriptor in the cold
    // path. The table is in the callable's registration block, not in the
    // descriptor, so the length is the only bound available here: an index past
    // it is unmapped rather than in-range-and-zero.
    uint64_t *func_id_to_addr_{nullptr};
    uint32_t func_id_to_addr_count_{0};

    // --- Thread/core configuration ---
    simpler::a2a3::HbgThreadPlan thread_plan_{};
    int32_t cores_total_num_{0};
    GraphMaterializer materializer_;
    CompletedTaskQueue sp_queues_[MAX_AICPU_THREADS];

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

    bool has_pending_work() const {
        return !materializer_.done() || completed_tasks_.load(std::memory_order_relaxed) < total_tasks_;
    }
    void flush_thread_diagnostics(int32_t thread_idx);
    // Assign discovered cores (cluster = 1 AIC + 2 AIV) round-robin across scheduler threads.
    bool assign_cores_to_threads();

    // Emergency shutdown: broadcast exit signal to every handshake'd core and
    // deinit their AICore register blocks. Idempotent.
    void emergency_shutdown(Runtime *runtime);
    // Request the named cores; an unpublished core is retired by its publisher.
    // The second-bit winner alone reads execution state and manages the window.
    int32_t retire_cores(Runtime *runtime, const int32_t *core_ids, int32_t core_num);
    void publish_retirement_cores(Runtime *runtime, const int32_t *core_ids, int32_t core_num);
    void publish_all_retirement_cores(Runtime *runtime);
    int32_t retire_claimed_cores(Runtime *runtime, const int32_t *core_ids, int32_t core_num);
    int32_t retire_all_cores(Runtime *runtime);

    void stop_failed_scheduler(Runtime *runtime);
    __attribute__((noinline, cold)) void fail_scheduler(Runtime *runtime, int32_t thread_idx, int32_t error_code);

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

    template <typename Publish>
    bool publish_task_batch(
        int32_t thread_idx, const PublishHandle *handles, int count, RegisterPublications::CoreMask &cores,
        Publish publish, bool update_idle_hint = true
    ) {
        for (int i = 0; i < count; ++i) {
            const int core = handles[i].core_id;
            cores[core / 64] |= 1ULL << (core % 64);
        }
        const bool published = sched_->register_publications.publish(thread_idx, cores, publish);
        if (update_idle_hint) publish_idle_cores(thread_idx);
        return published;
    }

    // `thread_idx` is the publishing Scheduler thread's index, used to select the
    // per-thread task-timing record; every call site already has it in scope.
    inline void publish_subtask_to_core(const PublishHandle &h, uint64_t dispatch_ts, int32_t thread_idx) {
        if (h.dispatch_timestamp_slot != nullptr) {
            *h.dispatch_timestamp_slot = dispatch_ts;
        }
        // Task-timing dispatch: earliest DATA_MAIN_BASE publication for a tagged
        // task, folded as min. Untagged tasks pay only this cache-hot compare and
        // never read the sys counter. Independent of chip swimlane level.
        if (h.task_timing_slot != TASK_TIMING_SLOT_NONE) {
            aicpu_task_timing_dispatch(h.task_timing_slot, thread_idx);
        }
        write_reg(h.reg_addr, RegId::DATA_MAIN_BASE, static_cast<uint64_t>(h.reg_task_id));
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

    // Early-dispatch (Hook 1). Mirrors dispatch_ready_tasks: owns its
    // own gating (off-PMU, this thread has a spare slot, and no normal ready work
    // is queued) and sets made_progress / try_pushed when it stages, so the caller
    // is a single unconditional call like normal dispatch. After normal dispatch
    // leaves idle cores spare, pre-stage the consumers of any RUNNING flagged
    // producer onto those cores with a non-zero src_payload (gated). Touches no dependency
    // state — the task is released by the doorbell at its normal ready-pop (Hook 2).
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
    // Returns true when a sync-start drain or a failed requeue interrupts this pass.
    bool dispatch_ready_tasks(
        int32_t thread_idx, CoreTracker &tracker, bool pmu_active, bool &made_progress, bool &try_pushed
    );

    // Shared MIX/idle/pending order. Pure stages filter physical lanes in their
    // leaf queries; residual_mix() refreshes the prefix for peer-idle hints.
    template <typename StageFn, typename ResidualMixFn>
    void run_staging_order(int32_t thread_idx, bool pmu_active, StageFn &&stage, ResidualMixFn &&residual_mix);

    // Recompute after batches that can occupy or release idle cores (including MIX PENDING).
    void publish_idle_cores(int32_t thread_idx) {
        if (thread_plan_.scheduler_count() > 1) idle_core_hints_[thread_idx].publish(core_trackers_[thread_idx]);
    }

    bool has_idle_in_other_threads(int32_t self_thread_idx, ResourceShape shape) const;

    // =========================================================================
    // Completion & drain (scheduler_completion.cpp)
    // =========================================================================

    static SlotTransition decide_slot_transition(
        int32_t reg_task_id, int32_t reg_state, int32_t running_id, int32_t pending_id, bool pending_gated = false
    );

    [[nodiscard]] bool complete_slot_task(
        ChipTaskSlotState &slot_state, int32_t expected_reg_task_id, SubtaskSlot subslot, int32_t thread_idx,
        int32_t core_id, Handshake *hank, int32_t &completed_this_turn
#if SIMPLER_DFX
        ,
        uint64_t dispatch_ts, uint64_t finish_ts
#endif
    );

    static void promote_pending_to_running(CoreExecState &core);
    static void clear_running_slot(CoreExecState &core);

    [[nodiscard]] LoopAction check_running_cores_for_completion(
        int32_t thread_idx, Handshake *hank, int32_t &completed_this_turn, int32_t &cur_thread_completed,
        bool &made_progress
    );

    bool enter_drain_mode(ChipTaskSlotState *slot_state, int32_t block_num);
    int32_t count_global_available(ResourceShape shape, LaneMask lanes, bool include_pending = false);
    struct SyncStartStageResult {
        int32_t staged_blocks{0};
        int32_t running_cores{0};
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
    // Cold path: exit checks, stall diagnostics, profiling (scheduler_cold_path.cpp)
    // =========================================================================

    // The latched-error test both exit checks below share. Deliberately NOT marked
    // cold/noinline: it is inlined into each of them, so neither pays a frame for
    // the shared half — check_exit_conditions runs on every dispatch pass.
    LoopAction check_latched_sched_error(int32_t thread_idx, SharedMemoryHeader *header, Runtime *runtime);

    // Dispatch-loop exit check: latched scheduler error, then the completion
    // count against the run's task total. check_idle_fatal_error below is the
    // error-only half, for the idle path that has no count to compare.
    __attribute__((noinline, cold)) LoopAction
    check_exit_conditions(int32_t thread_idx, SharedMemoryHeader *header, Runtime *runtime, int32_t &task_count);

    __attribute__((noinline, cold)) LoopAction
    check_idle_fatal_error(int32_t thread_idx, SharedMemoryHeader *header, Runtime *runtime);

    __attribute__((noinline)) bool check_idle_timeout(
        int32_t thread_idx, SharedMemoryHeader *header, Runtime *runtime, uint64_t scheduler_timeout_cycles,
        uint64_t last_progress_ts, int32_t &idle_iterations, int32_t last_progress_count, int32_t &timeout_rc,
        AicpuPhaseTimer &sched_timer
    );

    __attribute__((noinline)) bool check_resolution_timeout(
        int32_t thread_idx, SharedMemoryHeader *header, Runtime *runtime, uint64_t now,
        uint64_t scheduler_timeout_cycles, uint64_t observed_materialization, uint64_t &last_progress_ts,
        AicpuPhaseTimer &sched_timer
    );

    __attribute__((noinline, cold)) void log_stall_diagnostics(
        int32_t thread_idx, int32_t task_count, int32_t idle_iterations, int32_t last_progress_count,
        StallDumpReport report
    );

    __attribute__((noinline, cold)) void log_shutdown_stall_snapshot(
        int32_t trigger_thread_idx, int32_t trigger_idle_iterations, int32_t trigger_last_progress_count
    );

    __attribute__((noinline, cold)) int32_t handle_timeout_exit(
        int32_t thread_idx, SharedMemoryHeader *header, Runtime *runtime, int32_t idle_iterations,
        int32_t last_progress_count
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
