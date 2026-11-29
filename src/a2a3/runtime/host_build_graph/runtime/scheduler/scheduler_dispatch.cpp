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
#include "device/graph_image_source.h"
#include "scheduler_context.h"

#include <algorithm>
#include <cinttypes>
#include <limits>

#include "assert_compat.h"  // debug_assert
#include "host_build_graph/common.h"

#include "common/unified_log.h"
#include "aicpu/aicpu_device_config.h"
#include "aicpu/device_time.h"
#include "callable.h"
#include "common/chip_swimlane_profiling.h"
#include "common/memory_barrier.h"
#include "common/platform_config.h"
#include "host_build_graph/device/async_poll_phase_accumulator.h"
#include "host_build_graph/runtime_status.h"
#include "host_build_graph/runtime_core.h"
#include "runtime.h"
#include "spin_hint.h"

// Performance profiling headers
#include "aicpu/chip_swimlane_collector_aicpu.h"
#include "aicpu/pmu_collector_aicpu.h"
#include "aicpu/args_dump_aicpu.h"

#ifndef unlikely
#define unlikely(x) __builtin_expect(!!(x), 0)
#endif

// AICore materializes args[] from src_payload on the gated path using the
// byte offsets in dispatch_payload.h (the AICore .o cannot see TaskPayload).
// Pin those constants to the real layout here, where the struct is fully visible.
static_assert(offsetof(TaskPayload, tensor_count) == TASKPAYLOAD_TENSOR_COUNT_OFFSET);
static_assert(offsetof(TaskPayload, scalar_count) == TASKPAYLOAD_SCALAR_COUNT_OFFSET);
static_assert(offsetof(TaskPayload, tensors) == TASKPAYLOAD_TENSORS_DELTA_OFFSET);
static_assert(offsetof(TaskPayload, scalars) == TASKPAYLOAD_SCALARS_DELTA_OFFSET);
static_assert(sizeof(simpler::hbg::Tensor) == TASKPAYLOAD_TENSOR_STRIDE);

// =============================================================================
// Dispatch helpers
// =============================================================================

namespace {
#if SIMPLER_DFX
void capture_shared_ready_depth(SchedulerState *scheduler, int16_t shared_depth[CHIP_SWIMLANE_NUM_QUEUE_SHAPES]) {
    // Each shape's dispatch depth combines its regular lane with the sync-start
    // lane; both feed dispatch_ready_tasks for that shape. The clamp is
    // load-bearing: CHIP_PROF_READYQUEUE_SIZE is in the low thousands today but
    // grows with platform scaling, and a depth above 32767 would wrap to a
    // negative int16_t and silently corrupt the snapshot.
    constexpr size_t kMax = static_cast<size_t>(std::numeric_limits<int16_t>::max());
    for (int shape = 0; shape < CHIP_SWIMLANE_NUM_QUEUE_SHAPES; shape++) {
        const size_t depth = scheduler->ready_queues[shape].size() + scheduler->ready_sync_queues[shape].size();
        shared_depth[shape] = static_cast<int16_t>(std::min(depth, kMax));
    }
}
#endif
}  // namespace

// The early-dispatch core bitmask (EARLY_DISPATCH_CORE_MASK_WORDS * 64 bits) must cover
// every global core_id, and the per-core doorbell table is sized to match.
static_assert(
    RUNTIME_MAX_WORKER <= EARLY_DISPATCH_CORE_MASK_WORDS * 64, "staged_core_mask too small for RUNTIME_MAX_WORKER cores"
);

const char *SchedulerContext::shape_name(ResourceShape shape) {
    switch (shape) {
    case ResourceShape::AIC:
        return "AIC";
    case ResourceShape::AIV:
        return "AIV";
    case ResourceShape::MIX:
        return "MIX";
    case ResourceShape::DUMMY:
        return "DUMMY";
    }
    return "UNKNOWN";
}

bool SchedulerContext::has_idle_in_other_threads(int32_t self_thread_idx, ResourceShape shape) const {
    // Cross-thread read of peer trackers without explicit synchronization. The
    // backing `core_states_` is a naturally aligned uint64_t; aarch64 guarantees
    // single-copy atomicity for an 8-byte aligned load, so no torn read. The
    // value is consumed only as a scheduling *hint* — a stale read at worst
    // causes one missed/extra pending dispatch, corrected on the next iteration.
    // Drain-mode cross-thread writes are serialized by handle_drain_mode's ack
    // barrier (all peers spin out of the dispatch path before any tracker
    // mutation), so this routine is never racing the drain worker.
    for (int32_t t = 0; t < active_sched_threads_; t++) {
        if (t == self_thread_idx) continue;
        if (core_trackers_[t].get_idle_core_offset_states(shape).has_value()) {
            return true;
        }
    }
    return false;
}

int SchedulerContext::pop_ready_tasks_batch(
    ChipReadyQueue *queues, ResourceShape shape, int32_t thread_idx, CapturedReadySlot *out, int max_count
) {
#if SIMPLER_DFX
    auto &chip_swimlane = sched_chip_swimlane_[thread_idx];
#if SIMPLER_SCHED_PROFILING
    extern uint64_t g_sched_pop_atomic_count[], g_sched_pop_wait_cycle[];
    uint64_t t_pop_start = get_sys_cnt_aicpu();
    int count = sched_->get_ready_tasks_batch(
        queues, shape, out, max_count, g_sched_pop_atomic_count[thread_idx], g_sched_pop_wait_cycle[thread_idx]
    );
    chip_swimlane.sched_dispatch_pop_cycle += (get_sys_cnt_aicpu() - t_pop_start);
#else
    int count = sched_->get_ready_tasks_batch(queues, shape, out, max_count);
#endif
    if (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES) {
        if (count > 0) {
            chip_swimlane.pop_hit += count;
        } else {
            chip_swimlane.pop_miss++;
        }
    }
#else
    (void)thread_idx;
    int count = sched_->get_ready_tasks_batch(queues, shape, out, max_count);
#endif
    return count;
}

void SchedulerContext::build_payload(
    DispatchPayload &dispatch_payload, ChipTaskSlotState &slot_state, SubtaskSlot subslot, int32_t block_idx,
    bool force_gate
) {
    int32_t slot_idx = static_cast<int32_t>(subslot);
    uint64_t callable_addr = get_function_bin_addr(slot_state.to_descriptor().kernel_id[slot_idx]);
    const CoreCallable *callable = reinterpret_cast<const CoreCallable *>(callable_addr);
    dispatch_payload.function_bin_addr = callable->resolved_addr();
    auto &payload = slot_state.to_payload();
    // A claimed early-stage range stays gated even if producer completion flips
    // the shared state before this payload is built. All other dispatches run on
    // pickup.
    if (SchedulerState::should_gate_early_dispatch(
            force_gate, payload.early_dispatch_state.load(std::memory_order_relaxed)
        )) {
        // Gated task: hand the idle AICore the source payload (non-zero = gate) and
        // let it fill args[0..num_args) itself during its doorbell wait, instead of
        // paying the arg-vector write on this scheduler thread.
        dispatch_payload.src_payload = reinterpret_cast<uint64_t>(&payload.argument_source());
    } else {
        // Ready task: fill args here; src_payload = 0 signals AICore to run on pickup.
        dispatch_payload.src_payload = 0;
        int n = 0;
        // Both regions are resolved once: the args[] stores below could alias the
        // payload as far as the compiler knows, so re-resolving a delta per element
        // would reload it on every iteration.
        const simpler::hbg::Tensor *tensors = payload.tensor_data();
        const int32_t tensor_count = payload.tensor_count;
        for (int32_t i = 0; i < tensor_count; i++) {
            dispatch_payload.args[n++] = reinterpret_cast<uint64_t>(&tensors[i]);
        }
        const uint64_t *scalars = payload.scalar_data();
        const int32_t scalar_count = payload.scalar_count;
        for (int32_t i = 0; i < scalar_count; i++) {
            dispatch_payload.args[n++] = scalars[i];
        }
    }
    dispatch_payload.local_context.block_idx = block_idx;
    dispatch_payload.local_context.block_num = slot_state.logical_block_num;
    // AsyncCtx's slab pointers + capacity are prefilled once per (core, buf_idx)
    // in init(); only task_token varies per dispatch. deferred_slab is never null
    // on this path, so task_token is always the live task id (matches the old
    // AsyncCtx::make(non-null) result). args[PAYLOAD_LOCAL_CONTEXT_INDEX] /
    // [PAYLOAD_GLOBAL_CONTEXT_INDEX] are per-(core, buf_idx) constants, also
    // prefilled in init().
    dispatch_payload.local_context.async_ctx.task_token = slot_state.to_descriptor().task_id;
}

SchedulerContext::PublishHandle SchedulerContext::prepare_subtask_to_core(
    int32_t thread_idx, int32_t core_offset, ChipTaskSlotState &slot_state, SubtaskSlot subslot, bool to_pending,
    int32_t block_idx, bool force_gate
) {
    CoreTracker &tracker = core_trackers_[thread_idx];
    auto core_id = tracker.get_core_id_by_offset(core_offset);
    CoreExecState &core_exec_state = core_exec_states_[core_id];

    core_exec_state.dispatch_seq++;
    uint32_t reg_task_id = core_exec_state.dispatch_seq & TASK_ID_MASK;
    static_assert(
        (TASK_ID_MASK - AICORE_EXIT_SIGNAL + 1) % 2 == 0, "Sentinel skip must be even to preserve dual-buffer parity"
    );
    if (reg_task_id >= AICORE_EXIT_SIGNAL) {
        core_exec_state.dispatch_seq += (TASK_ID_MASK - reg_task_id + 1);
        reg_task_id = core_exec_state.dispatch_seq & TASK_ID_MASK;
    }

    uint32_t buf_idx = reg_task_id & 1u;
    DispatchPayload &payload = payload_per_core_[core_id][buf_idx];
    // The deferred_slab is NOT reset here: it is init-cleared once and the
    // completion path re-clears count only after a task actually recorded a
    // deferred completion (count > 0), which is rare. A non-deferred task never
    // touches count/error_code, so the slab stays clean without a per-dispatch
    // write — keeping this cold per-core line off the dispatch path.
    build_payload(payload, slot_state, subslot, block_idx, force_gate);

    if (to_pending) {
        core_exec_state.pending_subslot = subslot;
        core_exec_state.pending_slot_state = &slot_state;
        core_exec_state.pending_reg_task_id = static_cast<int32_t>(reg_task_id);
    } else {
        core_exec_state.running_subslot = subslot;
        core_exec_state.running_slot_state = &slot_state;
        core_exec_state.running_reg_task_id = static_cast<int32_t>(reg_task_id);
        tracker.change_core_state(core_offset);
    }
    tracker.set_pending_occupied(core_offset);

    LOG_DEBUG(
        "Thread %d: Dispatched %s %s task 0x%" PRIx64 " kernel_id=[%d,%d,%d] block_idx=%d/total_blocks=%d to"
        " core_offset=%d core_id=%d reg_task_id=%u",
        thread_idx, to_pending ? "pending" : "idle", subslot_name(subslot),
        TaskId::to_uint64(slot_state.to_descriptor().task_id), slot_state.to_descriptor().kernel_id[0],
        slot_state.to_descriptor().kernel_id[1], slot_state.to_descriptor().kernel_id[2], block_idx,
        slot_state.logical_block_num, core_offset, core_id, reg_task_id
    );

    // AICore buffer rotation lives on the dispatch path: count this dispatch
    // and rotate before write_reg when we're about to cross a BUFFER_SIZE
    // boundary. The completion-before-dispatch invariant makes this race-free
    // (all prior tasks on this core have FIN'd, so AICore has dcci'd their
    // records out of the old buffer). Gated on the same enable bit as flush
    // so level=1 (TASK_TIMING-only) participates without needing complete_task.
#if SIMPLER_DFX
    if (chip_swimlane_level_ != ChipSwimlaneLevel::DISABLED) {
        chip_swimlane_aicpu_on_aicore_dispatch(core_id, thread_idx, reg_task_id);
    }
#endif

    uint64_t *dispatch_timestamp_slot = nullptr;
#if SIMPLER_DFX
    if (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHEDULE_TIMING) {
        dispatch_timestamp_slot =
            to_pending ? &core_exec_state.pending_dispatch_timestamp : &core_exec_state.running_dispatch_timestamp;
    }
#endif

    return PublishHandle{
        core_exec_state.reg_addr, reg_task_id, core_id, dispatch_timestamp_slot, slot_state.task_attrs.timing_slot()
    };
}

int SchedulerContext::prepare_block_for_dispatch(
    int32_t thread_idx, int32_t core_offset, ChipTaskSlotState &slot_state, ResourceShape shape, bool to_pending,
    int32_t block_idx, PublishHandle *out_handles, bool force_gate
) {
#if SIMPLER_DFX
    if (is_dump_args_enabled()) {
        dump_args_for_task<SUBTASK_SLOT_COUNT>(
            thread_idx, slot_state.to_descriptor(), slot_state.to_payload(), slot_state.active_mask,
            ArgsDumpStage::BEFORE_DISPATCH,
            [this](int32_t func_id) {
                return get_function_bin_addr(func_id);
            },
            &slot_state.to_payload().dump_metadata
        );
    }
#endif
    CoreTracker &tracker = core_trackers_[thread_idx];
    if (shape == ResourceShape::MIX) {
        LaneMask lanes = slot_state.active_mask;
        int n = 0;
        // Per-core slot placement (#1308): an idle used core takes its running slot
        // (tracked by the completion poller), a busy used core takes its gated pending slot
        // (promoted on completion). Gated sync_start staging relies on this — it passes
        // to_pending=true so every busy core opts into a pending slot; the non-zero
        // src_payload gate keeps the whole cohort waiting for the rendezvous.
        if (lanes.has_aic()) {
            bool p = to_pending && !tracker.is_aic_core_idle(core_offset);
            out_handles[n++] = prepare_subtask_to_core(
                thread_idx, tracker.get_aic_core_offset(core_offset), slot_state, SubtaskSlot::AIC, p, block_idx,
                force_gate
            );
        }
        if (lanes.has_aiv0()) {
            bool p = to_pending && !tracker.is_aiv0_core_idle(core_offset);
            out_handles[n++] = prepare_subtask_to_core(
                thread_idx, tracker.get_aiv0_core_offset(core_offset), slot_state, SubtaskSlot::AIV0, p, block_idx,
                force_gate
            );
        }
        if (lanes.has_aiv1()) {
            bool p = to_pending && !tracker.is_aiv1_core_idle(core_offset);
            out_handles[n++] = prepare_subtask_to_core(
                thread_idx, tracker.get_aiv1_core_offset(core_offset), slot_state, SubtaskSlot::AIV1, p, block_idx,
                force_gate
            );
        }
#if SIMPLER_DFX
        sched_chip_swimlane_[thread_idx].phase_dispatch_count += lanes.count();
#endif
        return n;
    } else if (shape == ResourceShape::AIC) {
        out_handles[0] = prepare_subtask_to_core(
            thread_idx, core_offset, slot_state, SubtaskSlot::AIC, to_pending, block_idx, force_gate
        );
#if SIMPLER_DFX
        sched_chip_swimlane_[thread_idx].phase_dispatch_count += 1;
#endif
        return 1;
    } else {
        out_handles[0] = prepare_subtask_to_core(
            thread_idx, core_offset, slot_state, SubtaskSlot::AIV0, to_pending, block_idx, force_gate
        );
#if SIMPLER_DFX
        sched_chip_swimlane_[thread_idx].phase_dispatch_count += 1;
#endif
        return 1;
    }
}

bool SchedulerContext::requeue_ready_tasks(
    int32_t thread_idx, ChipReadyQueue &queue, const CapturedReadySlot *entries, int count, ResourceShape shape
) {
    const bool pushed =
        count == 1 ? queue.push_shaped(entries[0], shape) : queue.push_shaped_batch(entries, nullptr, count, shape);
    if (pushed) return true;
    // Leave completed_ to the shared shutdown election when this dispatch pass stops.
    sched_->latch_ready_queue_overflow(thread_idx);
    return false;
}

LaneMask SchedulerContext::unreserved_mix_lanes(MixPriority priority, LaneMask &observed) const {
    const int mix = static_cast<int>(ResourceShape::MIX);
    LaneMask current = sched_->ready_sync_queues[mix].mix_demand();
    if (priority != MixPriority::ReadySync) current = current.merged_with(sched_->ready_queues[mix].mix_demand());
    if (priority == MixPriority::Early) {
        current = current.merged_with(sched_->early_sync_start_queue.mix_demand());
        current = current.merged_with(sched_->early_dispatch_queues[mix].mix_demand());
    }
    if (drain_state_.sync_start_pending.load(std::memory_order_acquire) != 0) current = LaneMask::all();
    observed = observed.merged_with(current);
    return LaneMask::all().without(observed);
}

void SchedulerContext::dispatch_shape(
    int32_t thread_idx, ChipReadyQueue *disp_queues, ResourceShape shape, CoreTracker::DispatchPhase phase,
    CoreTracker &tracker, bool &stop_dispatch, bool &made_progress, bool &try_pushed, MixPriority priority,
    LaneMask &observed
) {
#if SIMPLER_SCHED_PROFILING
    auto &chip_swimlane = sched_chip_swimlane_[thread_idx];
#endif
    if (stop_dispatch) return;

    bool is_pending = (phase == CoreTracker::DispatchPhase::PENDING);
    bool is_mix = (shape == ResourceShape::MIX);
    auto cores = is_mix ? tracker.get_cluster_offset_states() :
                          tracker.get_dispatchable_cores(shape, phase, unreserved_mix_lanes(priority, observed));
    if (!cores.has_value()) return;

    while (cores.has_value() && !stop_dispatch) {
        int want = cores.count();
        CapturedReadySlot batch[CoreTracker::MAX_CLUSTERS * 3];
        int got = pop_ready_tasks_batch(disp_queues, shape, thread_idx, batch, want);
        if (got == 0) break;

        // sync_start exclusion gate.
        //
        // When the popped batch contains a sync_start task we MUST publish each
        // prior task with its own wmb so AICore receives them with time
        // separation. The drain coordinator's `count_global_available()` check
        // reads the per-thread CoreTracker, and although `prepare_block_for_dispatch`
        // marks cores occupied synchronously, the head-start between successive
        // tasks is what lets the surrounding completion loop catch up on FINs in
        // the retry window when the sync_start task hits insufficient resources.
        // Bursting all prior tasks at the end of the pop (cross-task batching)
        // collapses that head-start and causes spmd_sync_start_stress to time
        // out via 507018 on ~40% of runs — see
        // docs/investigations/2026-06-cross-task-batched-publish.md.
        //
        // When the batch carries no sync_start task, no drain entry can happen
        // in this pop, so we hoist `handles[]`, `wmb()`, and the publish loop
        // out of the per-task body. One wmb amortizes across all tasks and one
        // dispatch_ts is shared, which restores ~60 ns first-to-last AICore
        // start span for single-block decode kernels (out_proj, q_proj, ...).
        // Detection is a single mask check per task — cheap relative to even
        // one register write.
        bool any_sync_start = false;
        for (int bi = 0; bi < got; bi++) {
            if ((batch[bi].ptr())->task_attrs.requires_sync_start()) {
                any_sync_start = true;
                break;
            }
        }

        // handles[] is sized for the MIX worst case: total claims across the
        // pop bounded by `cores.count() ≤ MAX_CLUSTERS`, and each block
        // contributes ≤ 3 subtasks for MIX.
        PublishHandle handles[CoreTracker::MAX_CLUSTERS * 3];
        int handle_count = 0;
        bool dispatched_any = false;
        // Logical block ranges published by this pop. AIV can pop two entries per
        // cluster, so this ledger has the same worst-case bound as handles[].
        ChipTaskSlotState *published_list[CoreTracker::MAX_CLUSTERS * 3];
        int16_t published_counts[CoreTracker::MAX_CLUSTERS * 3];
        int published_n = 0;
#if SIMPLER_SCHED_PROFILING
        uint64_t t_setup_start = get_sys_cnt_aicpu();
#endif

        // Flush prepared-but-unpublished handles. Required before
        // `enter_drain_mode` so the drain coordinator sees cores as occupied,
        // and at the per-task boundary when `any_sync_start` is true.
        //
        // The publication ledger is settled around the flush, not after it:
        // every task whose blocks are in `handles[]` accounts BEFORE the token
        // writes (so PUBLISHED precedes the tokens whose FINs drive completion)
        // and the tasks that reached their total seal AFTER, once their tokens
        // are out.
        auto flush_publish = [&]() {
            int seal_n = 0;
            if (handle_count == 0) return;
            RegisterPublications::CoreMask cores{};
            publish_task_batch(thread_idx, handles, handle_count, cores, [&] {
                for (int i = 0; i < published_n; i++) {
                    if (sched_->account_published_blocks(*published_list[i], published_counts[i])) {
                        published_list[seal_n++] = published_list[i];
                    }
                }
                wmb();
                uint64_t dispatch_ts = 0;
#if SIMPLER_DFX
                if (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHEDULE_TIMING) {
                    dispatch_ts = get_sys_cnt_aicpu();
                }
#endif
                for (int i = 0; i < handle_count; i++) {
                    publish_subtask_to_core(handles[i], dispatch_ts, thread_idx);
                }
                made_progress = true;
            });
            published_n = 0;
            handle_count = 0;
            for (int i = 0; i < seal_n; i++) {
                sched_->seal_ed_publish_list(*published_list[i]);
            }
        };

        for (int bi = 0; bi < got; bi++) {
            ChipTaskSlotState *slot_state = batch[bi].ptr();
            if (!is_mix) {
                cores &= tracker.get_dispatchable_cores(shape, phase, unreserved_mix_lanes(priority, observed));
                if (!cores.has_value()) {
                    flush_publish();
                    if (!requeue_ready_tasks(
                            thread_idx, disp_queues[static_cast<int32_t>(shape)], &batch[bi], got - bi, shape
                        )) {
                        stop_dispatch = true;
                        return;
                    }
                    break;
                }
            }
            CoreTracker::BitStates selected_mix_clusters(0ULL);

            if (is_mix) {
                LaneMask lanes = slot_state->active_mask;
                auto wanted = is_pending ? CoreTracker::MixPlacement::PENDING : CoreTracker::MixPlacement::RUNNING;
                selected_mix_clusters = tracker.get_mix_cluster_offset_states(lanes, wanted) & cores;
                if (!selected_mix_clusters.has_value()) {
                    if (!requeue_ready_tasks(
                            thread_idx, disp_queues[static_cast<int32_t>(shape)], &batch[bi], 1, shape
                        )) {
                        stop_dispatch = true;
                        return;
                    }
                    continue;
                }
            }

            // (Early-dispatch pre-staged tasks never reach this ready-pop: the
            // completion path rings their doorbell the instant their last
            // producer completes, bypassing the ready queue.)

            if (slot_state->task_attrs.requires_sync_start()) {
                if (is_pending) {
                    if (!requeue_ready_tasks(
                            thread_idx, disp_queues[static_cast<int32_t>(shape)], &batch[bi], 1, shape
                        )) {
                        stop_dispatch = true;
                        return;
                    }
                    continue;
                }
                int32_t available = is_mix ? selected_mix_clusters.count() : cores.count();
                if (available < slot_state->logical_block_num) {
                    flush_publish();
                    const bool reserved_shape =
                        !is_mix &&
                        (shape == ResourceShape::AIC ? observed.has_aic() : observed.has_aiv0() || observed.has_aiv1());
                    if (reserved_shape) {
                        if (!requeue_ready_tasks(
                                thread_idx, disp_queues[static_cast<int32_t>(shape)], &batch[bi], 1, shape
                            )) {
                            stop_dispatch = true;
                            return;
                        }
                        continue;
                    }
                    if (!enter_drain_mode(slot_state, slot_state->logical_block_num)) {
                        if (!requeue_ready_tasks(
                                thread_idx, disp_queues[static_cast<int32_t>(shape)], &batch[bi], 1, shape
                            )) {
                            stop_dispatch = true;
                            return;
                        }
                    }
                    for (int rem = bi + 1; rem < got; rem++) {
                        if (!requeue_ready_tasks(
                                thread_idx, disp_queues[static_cast<int32_t>(shape)], &batch[rem], 1, shape
                            )) {
                            stop_dispatch = true;
                            return;
                        }
                    }
                    stop_dispatch = true;
                    break;
                }
            }

            if (!cores.has_value()) {
                flush_publish();
                // Concurrent producers may occupy the vacated cells before this unconsumed tail returns to its queue.
                // A full requeue terminates the run with READY_QUEUE_OVERFLOW.
                if (!requeue_ready_tasks(
                        thread_idx, disp_queues[static_cast<int32_t>(shape)], &batch[bi], got - bi, shape
                    )) {
                    stop_dispatch = true;
                    return;
                }
                break;
            }

            // Claim a contiguous range of blocks, hand the slot back to the
            // ready queue immediately, then perform the expensive dispatches.
            // This lets other schedulers concurrently claim and dispatch the
            // remaining blocks of the same SPMD task instead of spinning while
            // this thread fills all its own cores. Only local `start + b` is
            // read after the push — `next_block_idx` may already be advanced
            // by another scheduler that popped the slot.
            int32_t available = is_mix ? selected_mix_clusters.count() : cores.count();
            int32_t start = 0;
            int32_t claim = slot_state->claim_block_range(slot_state->logical_block_num, available, start);
            if (claim == 0) continue;
            dispatched_any = true;
            try_pushed = true;

            published_list[published_n] = slot_state;
            published_counts[published_n] = static_cast<int16_t>(claim);
            published_n++;

            if (start + claim < slot_state->logical_block_num) {
                if (!requeue_ready_tasks(thread_idx, disp_queues[static_cast<int32_t>(shape)], &batch[bi], 1, shape)) {
                    stop_dispatch = true;
                    return;
                }
            }

            for (int32_t b = 0; b < claim; b++) {
                auto core_offset = is_mix ? selected_mix_clusters.pop_first() : cores.pop_first();
                if (is_mix) {
                    cores.clear_bit(core_offset);
                }
                handle_count += prepare_block_for_dispatch(
                    thread_idx, core_offset, *slot_state, shape, is_pending, start + b, &handles[handle_count]
                );
            }

            // Sync_start exclusion: flush per task so prior tasks have head-
            // start time before any sync_start drain check. Normal batches
            // fall through and accumulate for one cross-task flush at the
            // end of the pop.
            if (any_sync_start) {
                flush_publish();
            }
        }

        flush_publish();
#if SIMPLER_SCHED_PROFILING
        chip_swimlane.sched_dispatch_setup_cycle += (get_sys_cnt_aicpu() - t_setup_start);
#endif

        if (!dispatched_any) break;

        if (!cores.has_value()) {
            cores = is_mix ? tracker.get_cluster_offset_states() :
                             tracker.get_dispatchable_cores(shape, phase, unreserved_mix_lanes(priority, observed));
        }
    }
}

template <typename StageFn, typename ResidualMixFn>
void SchedulerContext::run_staging_order(
    int32_t thread_idx, bool pmu_active, StageFn &&stage, ResidualMixFn &&residual_mix
) {
    using Phase = CoreTracker::DispatchPhase;
    static constexpr ResourceShape order[2][2] = {
        {ResourceShape::AIC, ResourceShape::AIV},
        {ResourceShape::AIV, ResourceShape::AIC},
    };
    if (stage(ResourceShape::MIX, Phase::IDLE)) return;
    for (ResourceShape shape : order[thread_idx & 1]) {
        if (stage(shape, Phase::IDLE)) return;
    }
    if (pmu_active) return;
    if (!has_idle_in_other_threads(thread_idx, ResourceShape::MIX)) {
        if (stage(ResourceShape::MIX, Phase::PENDING)) return;
    }
    for (ResourceShape shape : order[thread_idx & 1]) {
        const LaneMask allowed = residual_mix();
        const bool restricted_vector = shape == ResourceShape::AIV && (allowed.has_aiv0() != allowed.has_aiv1());
        // A shape-only peer hint cannot establish an idle core on the one eligible vector lane.
        if (!restricted_vector && has_idle_in_other_threads(thread_idx, shape)) continue;
        if (stage(shape, Phase::PENDING)) return;
    }
}

bool SchedulerContext::dispatch_ready_tasks(
    int32_t thread_idx, CoreTracker &tracker, bool pmu_active, bool &made_progress, bool &try_pushed
) {
    // Normal ready dispatch (is_ready): dispatch_shape places each block on pickup and
    // interrupts this pass on sync_start drain or a failed requeue.
    bool stop_dispatch = false;
    LaneMask observed = LaneMask::none();

    // Tier 0: ready sync_start cohorts take cores before any regular ready task
    // (sync_start > MIX > C/V within the normal source). Same order and machinery,
    // fed from ready_sync_queues; an oversized cohort arms the stop-the-world drain
    // (stop_dispatch), which also short-circuits the regular tier below.
    run_staging_order(
        thread_idx, pmu_active,
        [&](ResourceShape shape, CoreTracker::DispatchPhase phase) {
            dispatch_shape(
                thread_idx, sched_->ready_sync_queues, shape, phase, tracker, stop_dispatch, made_progress, try_pushed,
                MixPriority::ReadySync, observed
            );
            return stop_dispatch;
        },
        [&] {
            return unreserved_mix_lanes(MixPriority::ReadySync, observed);
        }
    );
    if (stop_dispatch) return true;

    // Tier 1: regular ready work.
    run_staging_order(
        thread_idx, pmu_active,
        [&](ResourceShape shape, CoreTracker::DispatchPhase phase) {
            dispatch_shape(
                thread_idx, sched_->ready_queues, shape, phase, tracker, stop_dispatch, made_progress, try_pushed,
                MixPriority::Ready, observed
            );
            return stop_dispatch;
        },
        [&] {
            return unreserved_mix_lanes(MixPriority::Ready, observed);
        }
    );
    return stop_dispatch;
}

// Stage the ALREADY-CLAIMED range [start, start+count) of consumer `c` onto
// thread_idx's idle then pending cores. The caller has atomically advanced
// next_block_idx by `count` AND re-pushed `c` for peers
// BEFORE calling this — so this, the expensive prepare+publish, runs CONCURRENTLY
// with peers staging other ranges of the same consumer. This mirrors the normal
// SPMD dispatch path (claim range -> re-push -> dispatch).
// `idle`/`pend` are this thread's free-core sets, sized so idle.count+pend.count >=
// count (the caller clamped the claim to them), so all `count` blocks get a core.
//
// Rule 1: idle cores -> gated task in the RUNNING slot. Rule 2: PENDING slot of
// cores running a real task -> promoted in when that task FINs (gated-pending Case
// 3.3 in decide_slot_transition completes the running FIN + promotes instead of
// waiting for an ack the gated task never sends). Each staged core stays
// pending_occupied while gated, so no second gated block stacks on it.
//
// Doorbell ownership: release flips STAGING->DISPATCHED and exchanges the shared
// mask to claim its bits. A late stager ORs its bits, then fetch-and-clears only
// those release did not take and rings them from its immutable local handles.
// The seq_cst order guarantees every gated core has exactly one writer.
int32_t SchedulerContext::stage_consumer_blocks(
    int32_t thread_idx, ChipTaskSlotState *c, ResourceShape shape, int32_t start, int32_t count,
    CoreTracker::BitStates &idle, CoreTracker::BitStates &pend
) {
    // Stamp the real pre-stage time (NOT 0) so the swimlane shows these blocks
    // dispatched during the producer's run, not at trace start.
    uint64_t early_dispatch_ts = get_sys_cnt_aicpu();
    uint64_t my_cores[EARLY_DISPATCH_CORE_MASK_WORDS] = {0};  // cores gated by this staging pass
    int32_t staged = 0;
    int32_t block = start;
    // Mirror the normal flush_publish (scheduler_dispatch.cpp wmb()+publish loop):
    // prepare ALL claimed blocks' payloads (idle bucket -> running slot, pend bucket
    // -> gated pending), then ONE wmb(), then publish. The wmb guarantees the
    // src_payload gate + source args are globally visible before any DATA_MAIN_BASE token —
    // without it a gated core can pick up the token and dcci a stale payload. The
    // shared `count` budget bounds total blocks <= free clusters/cores, so both
    // buckets fit one handles[] buffer.
    PublishHandle handles[CoreTracker::MAX_CLUSTERS * 3];
    int n = 0;
    auto prepare_from = [&](CoreTracker::BitStates &avail, bool to_pending) {
        while (count > 0 && avail.has_value()) {
            int32_t core_offset = avail.pop_first();
            n += prepare_block_for_dispatch(
                thread_idx, core_offset, *c, shape, to_pending, block, &handles[n], /*force_gate=*/true
            );
            block++;
            count--;
            staged++;
        }
    };
    if (idle.has_value()) prepare_from(idle, /*to_pending=*/false);
    if (pend.has_value()) prepare_from(pend, /*to_pending=*/true);
    // Account before the tokens, seal after them (see account_published_blocks).
    bool owns_seal = false;
    if (!publish_task_batch(thread_idx, handles, n, my_cores, [&] {
            owns_seal = sched_->account_published_blocks(*c, staged);
            wmb();
            for (int i = 0; i < n; i++) {
                publish_subtask_to_core(handles[i], early_dispatch_ts, thread_idx);
                int32_t cid = handles[i].core_id;
                sched_->early_dispatch_doorbell_table[cid].addr = handles[i].reg_addr;
                sched_->early_dispatch_doorbell_table[cid].token = handles[i].reg_task_id;
            }
        }))
        return 0;
    // Publish all this thread's gated cores into the shared mask in one OR per word
    // (vs one per subtask) so release sees them; seq_cst keeps the self-ring order.
    for (int w = 0; w < EARLY_DISPATCH_CORE_MASK_WORDS; w++)
        if (my_cores[w] != 0) c->to_payload().staged_core_mask[w].fetch_or(my_cores[w], std::memory_order_seq_cst);

    // Full publication and release are independent events. Doorbell ownership
    // is a two-sided seq_cst handshake between the fetch_or above and the
    // release path's early_dispatch_state store: each staged bit is claimed
    // exactly once, by whichever side observes the other's write, so a bit the
    // releaser missed is rung below and a bit it took is not rung twice.
    // published_block_count takes no part in that handshake, which is why the
    // accounting above may precede these rings: a consumer released by the
    // resulting publication cannot take cores this task's blocks already hold
    // (prepare_block_for_dispatch claimed them before any of this) and holds
    // nothing the rings below wait on.
    bool released =
        staged > 0 && c->to_payload().early_dispatch_state.load(std::memory_order_seq_cst) == EARLY_DISPATCH_DISPATCHED;

    // Claim only bits the release path did not take. Local handles remain valid
    // even if the shared per-core table is reused before this thread resumes.
    if (released) {
        uint64_t owned[EARLY_DISPATCH_CORE_MASK_WORDS] = {0};
        for (int w = 0; w < EARLY_DISPATCH_CORE_MASK_WORDS; w++) {
            if (my_cores[w] != 0) {
                owned[w] =
                    SchedulerState::claim_late_staged_doorbell_bits(c->to_payload().staged_core_mask[w], my_cores[w]);
            }
        }
        sched_->register_publications.publish(thread_idx, owned, [&] {
            for (int i = 0; i < n; i++) {
                int32_t cid = handles[i].core_id;
                SchedulerState::ring_claimed_local_doorbell(
                    owned[cid >> 6], cid, handles[i].reg_addr, handles[i].reg_task_id
                );
            }
        });
    }
    if (owns_seal) sched_->seal_ed_publish_list(*c);
    return staged;
}

// Early-dispatch analog of dispatch_shape: drain early_dispatch_queues[shape] and
// pre-stage claimed block ranges onto this thread's `shape` cores for `phase`. IDLE
// stages onto idle cores (RUNNING slot, gated); PENDING stages onto a running core's
// gated pending slot. A candidate is queued under its own shape, so the shape is
// the queue index (no per-consumer to_shape()). Returns the number of blocks staged.
int32_t SchedulerContext::early_dispatch_shape(
    int32_t thread_idx, ResourceShape shape, CoreTracker::DispatchPhase phase, LaneMask &observed
) {
    CoreTracker &tracker = core_trackers_[thread_idx];
    int32_t s = static_cast<int32_t>(shape);
    bool is_mix = (shape == ResourceShape::MIX);
    bool is_idle = (phase == CoreTracker::DispatchPhase::IDLE);

    // Size the pop exactly as dispatch_shape does: MIX to the cluster count, else the
    // phase's dispatchable-core count. Skip the queue entirely when no core is free
    // for this shape+phase (avoids a pointless pop + immediate push-back).
    CoreTracker::BitStates cores =
        is_mix ? tracker.get_cluster_offset_states() :
                 tracker.get_dispatchable_cores(shape, phase, unreserved_mix_lanes(MixPriority::Early, observed));
    if (!cores.has_value()) return 0;

    int32_t total_staged = 0;
    EarlyStagingScratch &scratch = early_staging_[thread_idx];
    CapturedReadySlot *batch = scratch.batch;
    TaskId *task_id_snapshots = scratch.task_id_snapshots;
    // Batch-pop in one queue op (fewer CAS than one pop per consumer); the pop is
    // bounded by the shape's capacity so the scratch above always holds it. Then for
    // each consumer: CLAIM a range sized to THIS thread's free cores by advancing
    // next_block_idx with a CAS (atomic — next_block_idx is shared with normal
    // dispatch, which also claims it if release routes the consumer to the ready
    // queue, so a plain store could double-dispatch), RE-PUSH it for peers, THEN do
    // the expensive prepare+publish. Re-pushing before staging lets peers claim the
    // next range and stage CONCURRENTLY — a wide consumer (online_softmax, 48 blocks)
    // is filled by all idle threads in parallel. When cores run out mid-batch the
    // unprocessed remainder is pushed back for peers (mirrors normal's captured batch requeue of
    // the unconsumed tail).
    int got = sched_->early_dispatch_queues[s].pop_shaped_batch(batch, task_id_snapshots, cores.count(), shape);
    for (int bi = 0; bi < got; bi++) {
        ChipTaskSlotState *c = batch[bi].ptr();
        if (c->to_descriptor().task_id != task_id_snapshots[bi]) continue;
        if (c->to_payload().early_dispatch_state.load(std::memory_order_acquire) != EARLY_DISPATCH_STAGING)
            continue;  // released

        // The single free-core bucket for this phase. For MIX, an active-mask-aware
        // whole-cluster scan keeps only the clusters whose placement matches the phase
        // (RUNNING placement for IDLE, PENDING placement for PENDING), matching normal
        // dispatch's classify_mix_cluster — unused cores in the cluster are ignored, so
        // a MIX whose unused AIV is busy is not stranded. For AIC/AIV it is just the
        // phase's dispatchable cores.
        CoreTracker::BitStates bucket;
        if (is_mix) {
            auto wanted = is_idle ? CoreTracker::MixPlacement::RUNNING : CoreTracker::MixPlacement::PENDING;
            LaneMask lanes = c->active_mask;
            bucket = tracker.get_mix_cluster_offset_states(lanes, wanted);
        } else {
            bucket = tracker.get_dispatchable_cores(shape, phase, unreserved_mix_lanes(MixPriority::Early, observed));
        }
        int32_t freecores = bucket.has_value() ? bucket.count() : 0;
        if (freecores == 0) {  // no cores for this shape+phase — give this + the unprocessed rest back
            // A dropped candidate keeps its STAGING claim and is recovered by the
            // producer release, which rings whatever is staged and routes the
            // unstaged remainder to the ready queue: release decides on
            // next_block_idx rather than on the claim state.
            if (!sched_->early_dispatch_queues[s].push_shaped_batch(
                    &batch[bi], &task_id_snapshots[bi], got - bi, shape
                ))
                LOG_DEBUG(
                    "[EARLY_DISPATCH] queue full on batch re-push, dropping %d candidate(s) to normal dispatch",
                    got - bi
                );
            break;
        }
        int32_t start = 0;
        int32_t claim = c->claim_block_range(c->logical_block_num, freecores, start);
        if (claim == 0) continue;  // nothing left to claim -> drop (no re-push)
        // Re-push for concurrent peers BEFORE the expensive staging.
        if (start + claim < c->logical_block_num) {
            if (!sched_->early_dispatch_queues[s].push_shaped(batch[bi], shape, task_id_snapshots[bi]))
                LOG_DEBUG(
                    "[EARLY_DISPATCH] queue full on re-push, consumer=0x%" PRIx64,
                    TaskId::to_uint64(c->to_descriptor().task_id)
                );
        }
        // stage_consumer_blocks fills the idle bucket (RUNNING slot) then the pend
        // bucket (gated pending); pass this phase's bucket in the matching slot and an
        // empty other so only the phase's cores are staged.
        CoreTracker::BitStates empty(0ULL);
        total_staged += is_idle ? stage_consumer_blocks(thread_idx, c, shape, start, claim, bucket, empty) :
                                  stage_consumer_blocks(thread_idx, c, shape, start, claim, empty, bucket);
    }
    return total_staged;
}

// Early-dispatch drain (idle pass) — the EARLY source's analog of dispatch_ready_tasks.
// Both sources share run_staging_order for the shape order (MIX strict priority, IDLE
// before PENDING, cross-thread idle gating: MIX-IDLE ▶ c/v-IDLE ▶ MIX-PEND ▶ c/v-PEND).
// Each handles its sync_start cohort FIRST as Tier 0: an exact local fit stages on
// one owner, while a capacity-short cohort falls back to the global drain.
// Returns the number of blocks staged this pass (for the EarlyDispatch swimlane bar).
int32_t SchedulerContext::try_early_dispatch(
    int32_t thread_idx, CoreTracker &tracker, bool pmu_active, bool &made_progress, bool &try_pushed
) {
    // Gate, owned here rather than by the caller (mirrors dispatch_ready_tasks
    // withholding PENDING under PMU internally):
    //   - pmu_active: staging gated work perturbs the single-issue PMU windows the
    //     same way dual-issue PENDING dispatch does, so early dispatch is off.
    //   - has_any_free_slot: this thread has no spare capacity to stage onto (a
    //     purely local read; a fully-occupied thread bails before touching shared
    //     queues).
    //   - ready queues empty: normal dispatch (both the ready sync_start lane and the
    //     regular ready_queues) strictly precedes early — there is no real ready task
    //     to delay only when every normal queue is drained.
    if (pmu_active || !tracker.has_any_free_slot()) return 0;
    for (int s = 0; s < NUM_RESOURCE_SHAPES; s++) {
        if (sched_->ready_sync_queues[s].size() > 0 || sched_->ready_queues[s].size() > 0) return 0;
    }

    int32_t total_staged = 0;

    // Publish-list drain: rescan the waiters a producer's publish event
    // detached. An all-published verdict claims the candidate and queues it
    // for pre-staging. The batch bound keeps one huge-fanout chain from
    // long-tailing a single idle pass; the remainder goes back to the queue.
    ChipTaskSlotState *waiter = nullptr;
    if (sched_->ed_publish_drain_queue.size() > 0 && sched_->ed_publish_drain_queue.pop_batch(&waiter, 1) == 1) {
        int32_t processed = 0;
        while (waiter != nullptr && processed < ED_PUBLISH_DRAIN_BATCH_MAX) {
            ChipTaskSlotState *next = waiter->next_in_ed_publish_list;
            const bool all_published = sched_->advance_ed_publish_scan(*waiter);
#if SIMPLER_SCHED_PROFILING
            sched_->ed_publish_stats.waiters_rescanned.fetch_add(1, std::memory_order_relaxed);
            if (all_published) {
                sched_->ed_publish_stats.candidates_ready.fetch_add(1, std::memory_order_relaxed);
            } else {
                sched_->ed_publish_stats.rehangs.fetch_add(1, std::memory_order_relaxed);
            }
#endif
            if (all_published) sched_->enqueue_early_dispatch_candidate(*waiter);
            processed++;
            waiter = next;
        }
        if (waiter != nullptr && !sched_->ed_publish_drain_queue.push(waiter)) {
            sched_->ed_publish_drain_drops.fetch_add(1, std::memory_order_relaxed);
        }
    }

    // ===== Tier 0: sync_start cohorts (highest occupancy tier, all-or-nothing) =====
    // sync_start candidates park in their own shape-agnostic queue. They cannot ride
    // early_dispatch_shape's per-thread partial range-claim: a partial cohort would strand
    // gated blocks nobody can ring. After claiming the per-task owner, first use the local
    // tracker when it can hold the entire cohort; only the capacity-short case arms the
    // stop-the-world drain. Both paths force-gate every block even if producer release races
    // STAGING -> DISPATCHED. A non-STAGING pop was already released and is dropped.
    TaskId sync_task_id_snapshot = TaskId::invalid();
    if (CapturedReadySlot captured = sched_->early_sync_start_queue.pop_sync_start(&sync_task_id_snapshot);
        !captured.is_null()) {
        ChipTaskSlotState *c = captured.ptr();
        bool current_sync_task =
            c->to_descriptor().task_id == sync_task_id_snapshot && c->task_attrs.requires_sync_start();
        if (current_sync_task && SchedulerState::try_claim_early_sync_drain(c->to_payload())) {
            if (c->to_payload().early_dispatch_state.load(std::memory_order_seq_cst) != EARLY_DISPATCH_STAGING) {
                if (!sched_->cancel_early_sync_drain(*c, captured, sync_task_id_snapshot, thread_idx))
                    return -SIMPLER_ERROR_READY_QUEUE_OVERFLOW;
            } else if (drain_state_.sync_start_pending.load(std::memory_order_acquire) == 0 &&
                       tracker.count_available_blocks(
                           c->active_mask.to_shape(), c->active_mask, /*include_pending=*/true
                       ) >= c->logical_block_num) {
                // From this point onward the operation is all-or-nothing. Only this
                // scheduler mutates its tracker, and global drain coordinators must
                // wait for this scheduler's generation-tagged ack before inspecting it.
                SchedulerState::mark_early_sync_drain_armed(c->to_payload());
                always_assert(c->next_block_idx.load(std::memory_order_seq_cst) == 0);
                SyncStartStageResult staged = stage_sync_start_cores(
                    c, c->logical_block_num, thread_idx, /*gated=*/true, /*record_drain_phases=*/false
                );
                always_assert(staged.staged_blocks == c->logical_block_num);
                c->to_payload().running_slot_count.store(
                    static_cast<int16_t>(staged.running_cores), std::memory_order_seq_cst
                );
                sched_->try_launch_sync_start_cohort(*c, thread_idx);
                SchedulerState::finish_early_sync_drain(c->to_payload());
                total_staged += staged.staged_blocks;
            } else if (enter_drain_mode(c, c->logical_block_num)) {
                SchedulerState::mark_early_sync_drain_armed(c->to_payload());
            } else {
                if (!sched_->cancel_early_sync_drain(*c, captured, sync_task_id_snapshot, thread_idx))
                    return -SIMPLER_ERROR_READY_QUEUE_OVERFLOW;
            }
        }
    }

    // Regular early staging (NOT is_ready): same MIX/idle/pending order as normal dispatch,
    // via the shared skeleton. early_dispatch_shape stages a gated block range and never
    // enters drain, so the stage callback always reports "no stop".
    LaneMask observed = LaneMask::none();
    run_staging_order(
        thread_idx, pmu_active,
        [&](ResourceShape shape, CoreTracker::DispatchPhase phase) {
            total_staged += early_dispatch_shape(thread_idx, shape, phase, observed);
            return false;
        },
        [&] {
            return unreserved_mix_lanes(MixPriority::Early, observed);
        }
    );

    // Staging is dispatch work: reset the idle/stall clock and route this iter's tail
    // cycles to the dispatch accumulator, exactly as normal dispatch does.
    if (total_staged > 0) {
        made_progress = true;
        try_pushed = true;
    }
    return total_staged;
}

// =============================================================================
// Dedicated resolution (P) thread
// =============================================================================

// P owns no AICore cores. It drains the per-S CompletedTaskQueues and runs
// complete_task for every finished task: publish task_states, drain the
// wake list (route/re-register waiters into the ready queues). As the
// completion-path producer of ready queues it runs beside M publication. P owns
// completed_tasks_ and the terminal completed_ flip, so the S threads keep
// dispatching until P has resolved the whole graph.
int32_t SchedulerContext::run_resolution_thread(Runtime *runtime, int32_t thread_idx) {
    always_assert(sched_ != nullptr);
    SharedMemoryHeader *header = sched_->sm_header;
    if (!header) {
        LOG_ERROR("resolution: header is null");
        return -1;
    }
    LOG_INFO("Thread %d: resolution (P) thread starting, serving %d schedulers", thread_idx, active_sched_threads_);

#if SIMPLER_DFX
    auto &chip_swimlane = sched_chip_swimlane_[thread_idx];
    chip_swimlane.reset();
    chip_swimlane.chip_swimlane_enabled = (chip_swimlane_level_ != ChipSwimlaneLevel::DISABLED);

    const bool record_sched_phases = chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES;
    auto record_p_phase = [&](SchedPhaseKind kind, uint64_t start_time, uint64_t end_time, uint32_t tasks_processed,
                              const int16_t shared_at_start[CHIP_SWIMLANE_NUM_QUEUE_SHAPES]) {
        int16_t shared_at_end[CHIP_SWIMLANE_NUM_QUEUE_SHAPES];
        capture_shared_ready_depth(sched_, shared_at_end);
        chip_swimlane_aicpu_record_sched_phase(
            thread_idx, kind, start_time, end_time, chip_swimlane.sched_loop_count, tasks_processed,
            /*pop_hit=*/0, /*pop_miss=*/0, shared_at_start, shared_at_end
        );
    };
    simpler::hbg::AsyncPollPhaseAccumulator async_poll_phase;
    int16_t async_poll_shared_at_start[CHIP_SWIMLANE_NUM_QUEUE_SHAPES] = {0};
    auto flush_async_poll = [&](uint64_t end_time) {
        if (!async_poll_phase.active()) return;
        // Consecutive empty polls are compacted into one bar whose duration is
        // their exact summed CPU time. Anchoring the compact bar at the flush
        // point preserves phase accounting without exporting one record per
        // spin iteration.
        const simpler::hbg::AsyncPollPhaseSummary summary = async_poll_phase.flush(end_time);
        record_p_phase(
            SchedPhaseKind::AsyncPoll, summary.start_time, summary.end_time, summary.resolved,
            async_poll_shared_at_start
        );
    };
#endif

    uint64_t last_progress_ts = get_sys_cnt_aicpu();
    uint64_t observed_materialization = materialization_progress_.load(std::memory_order_acquire);
    uint64_t scheduler_timeout_cycles = SCHEDULER_TIMEOUT_CYCLES;
    const int32_t scheduler_timeout_ms_override = get_scheduler_timeout_ms();
    if (scheduler_timeout_ms_override > 0) {
        scheduler_timeout_cycles =
            static_cast<uint64_t>(scheduler_timeout_ms_override) * PLATFORM_PROF_SYS_CNT_FREQ / 1000;
    }

    while (true) {
        const uint64_t prepared = materialization_progress_.load(std::memory_order_acquire);
        if (prepared != observed_materialization) {
            observed_materialization = prepared;
            last_progress_ts = get_sys_cnt_aicpu();
        }
        if (completed_.load(std::memory_order_acquire)) break;

#if SIMPLER_DFX
        chip_swimlane.sched_loop_count++;
#endif

        int32_t published_task_count = 0;
        if (check_exit_conditions(thread_idx, header, runtime, published_task_count) == LoopAction::BREAK_LOOP) break;

        int32_t resolved_this_pass = 0;
        bool resolved_any = false;
#if SIMPLER_DFX
        uint64_t resolve_t0 = 0;
        int16_t resolve_shared_at_start[CHIP_SWIMLANE_NUM_QUEUE_SHAPES] = {0};
        uint32_t resolve_count = 0;
#endif
        for (int32_t s = 0; s < active_sched_threads_ && !completed_.load(std::memory_order_acquire); s++) {
            ChipTaskSlotState *slot;
            while ((slot = sp_queues_[s].pop()) != nullptr) {
#if SIMPLER_DFX
                if (record_sched_phases && resolve_t0 == 0) {
                    resolve_t0 = get_sys_cnt_aicpu();
                    flush_async_poll(resolve_t0);
                    capture_shared_ready_depth(sched_, resolve_shared_at_start);
                }
#endif
                SchedulerState::TaskCompletionOutcome outcome = sched_->complete_task(*slot, thread_idx);
                if (outcome.error_code != SIMPLER_ERROR_NONE) {
                    fail_scheduler(runtime, thread_idx, outcome.error_code);
                    break;
                }
                resolved_this_pass += outcome.stream_tasks_completed;
                resolved_any = true;
#if SIMPLER_DFX
                resolve_count++;
#endif
            }
        }
#if SIMPLER_DFX
        if (resolve_t0 != 0) {
            record_p_phase(
                SchedPhaseKind::ResolveStandalone, resolve_t0, get_sys_cnt_aicpu(), resolve_count,
                resolve_shared_at_start
            );
        }
#endif
        if (completed_.load(std::memory_order_acquire)) break;

        // Async deferred completions, moved off the scheduler threads. Every
        // condition that fires resolves via complete_task inside
        // poll_and_complete, so async ready tasks also enter the ready queues
        // through P alone.
        if (rt_ != nullptr && rt_->aicore_mailbox != nullptr &&
            (sched_->async_wait_list.count > 0 || rt_->aicore_mailbox->has_pending())) {
#if SIMPLER_DFX
            uint64_t async_poll_t0 = 0;
            if (record_sched_phases) {
                if (!async_poll_phase.active()) {
                    capture_shared_ready_depth(sched_, async_poll_shared_at_start);
                    async_poll_phase.begin();
                }
                async_poll_t0 = get_sys_cnt_aicpu();
            }
#endif
            AsyncPollResult poll_result =
                sched_->async_wait_list.poll_and_complete<false>(rt_->aicore_mailbox, sched_, thread_idx);
#if SIMPLER_DFX
            if (async_poll_t0 != 0) {
                const uint64_t async_poll_t1 = get_sys_cnt_aicpu();
                const bool flush_poll_phase = async_poll_phase.add_poll(
                    async_poll_t0, async_poll_t1, static_cast<uint32_t>(poll_result.resolved),
                    poll_result.error_code != SIMPLER_ERROR_NONE
                );
                if (flush_poll_phase) {
                    flush_async_poll(async_poll_t1);
                }
            }
#endif
            if (poll_result.error_code != SIMPLER_ERROR_NONE) {
                fail_scheduler(runtime, thread_idx, poll_result.error_code);
                break;
            }
            resolved_this_pass += poll_result.completed;
            resolved_any = resolved_any || poll_result.resolved > 0;
        }

        // Dependency-only tasks (empty active_mask, or a predicate that failed)
        // route to dummy_ready_queue during resolution; P produces and drains it,
        // so the queue is single-threaded end to end. Loop until empty — a dummy's
        // resolution can make further dummies ready in the same pass.
        {
            constexpr int DUMMY_DRAIN_BATCH = 8;
            ChipTaskSlotState *dummy_batch[DUMMY_DRAIN_BATCH];
            int dummy_got;
#if SIMPLER_DFX
            uint64_t dummy_t0 = 0;
            int16_t dummy_shared_at_start[CHIP_SWIMLANE_NUM_QUEUE_SHAPES] = {0};
            uint32_t dummy_count = 0;
#endif
            while ((dummy_got = sched_->dummy_ready_queue.pop_batch(dummy_batch, DUMMY_DRAIN_BATCH)) > 0) {
#if SIMPLER_DFX
                if (record_sched_phases && dummy_t0 == 0) {
                    dummy_t0 = get_sys_cnt_aicpu();
                    flush_async_poll(dummy_t0);
                    capture_shared_ready_depth(sched_, dummy_shared_at_start);
                }
#endif
                for (int di = 0; di < dummy_got; di++) {
                    SchedulerState::TaskCompletionOutcome outcome = sched_->complete_task(*dummy_batch[di], thread_idx);
                    if (outcome.error_code != SIMPLER_ERROR_NONE) {
                        fail_scheduler(runtime, thread_idx, outcome.error_code);
                        break;
                    }
                    resolved_this_pass += outcome.stream_tasks_completed;
                    resolved_any = true;
#if SIMPLER_DFX
                    dummy_count++;
#endif
                }
                if (completed_.load(std::memory_order_acquire)) break;
            }
#if SIMPLER_DFX
            if (dummy_t0 != 0) {
                record_p_phase(
                    SchedPhaseKind::Dummy, dummy_t0, get_sys_cnt_aicpu(), dummy_count, dummy_shared_at_start
                );
            }
#endif
        }
        if (completed_.load(std::memory_order_acquire)) break;

        if (resolved_any) {
            if (resolved_this_pass > 0) {
                completed_tasks_.fetch_add(resolved_this_pass, std::memory_order_relaxed);
#if SIMPLER_SCHED_PROFILING
                // P owns the completion accounting, so it owns the profiling mirror too
                // (the S threads' completed_this_turn no longer feeds it in P mode).
                sched_->tasks_completed.fetch_add(resolved_this_pass, std::memory_order_relaxed);
#endif
            }
            last_progress_ts = get_sys_cnt_aicpu();
            continue;  // fast re-drain while work keeps arriving
        }

        // Idle: nothing to resolve this pass. A task legitimately in flight — some
        // thread still owns a RUNNING core — means P is merely waiting for that
        // task to finish, not stalled: refresh the budget and keep spinning
        // (mirrors resolve_and_dispatch's sibling-owns-running guard, so a task
        // that runs longer than the timeout does not false-latch here). Only latch
        // a hang when work is outstanding AND no thread anywhere owns a running
        // task — a genuine forward-progress stall / pre-dispatch deadlock.
        uint64_t now = get_sys_cnt_aicpu();
        if (now - last_progress_ts > scheduler_timeout_cycles) {
            const int32_t total = total_tasks_;
            bool outstanding = !materialization_done_.load(std::memory_order_acquire) ||
                               (total > 0 && completed_tasks_.load(std::memory_order_relaxed) < total);
            if (outstanding && no_thread_owns_running_task()) {
                LOG_ERROR(
                    "Thread %d: P resolution stall (%d/%d resolved)", thread_idx,
                    completed_tasks_.load(std::memory_order_relaxed), total
                );
                fail_scheduler(runtime, thread_idx, SIMPLER_ERROR_SCHEDULER_TIMEOUT);
                break;
            }
            last_progress_ts = now;  // a task is still running (or none outstanding): not a stall
        }
        SPIN_WAIT_HINT();
    }

#if SIMPLER_DFX
    flush_async_poll(get_sys_cnt_aicpu());
    // P owns no cores, so the AICore-keyed flushes below iterate an empty core
    // list; the sched-phase-buffer flush is the one that matters — it drains any
    // per-thread records P wrote (e.g. under SCHED_PROFILING) so they are not lost.
    if (chip_swimlane.chip_swimlane_enabled) {
        chip_swimlane_aicpu_flush(
            thread_idx, core_trackers_[thread_idx].core_ids(), core_trackers_[thread_idx].core_num()
        );
        if (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES) {
            chip_swimlane_aicpu_flush_sched_phase_buffer(thread_idx);
        }
    }
    if (is_dump_args_enabled()) {
        dump_args_flush(thread_idx);
        // After this lane's last flush, so the settled counts include every
        // record it will ever publish. One producer per dump thread, and this
        // is the thread that owns this one; a thread reaches exactly one of
        // these exits, so no lane is settled twice.
        dump_args_close_run(thread_idx);
    }
    if (is_pmu_enabled()) {
        pmu_aicpu_flush_buffers(
            thread_idx, core_trackers_[thread_idx].core_ids(), core_trackers_[thread_idx].core_num()
        );
    }
#endif

    return completed_tasks_.load(std::memory_order_relaxed);
}

// =============================================================================
// Main scheduler dispatch loop
// =============================================================================

int32_t SchedulerContext::run_materialization_thread(Runtime *runtime, int32_t thread_idx) {
    always_assert(sched_ != nullptr);
    SharedMemoryHeader *header = sched_->sm_header;
    if (header == nullptr) return -1;
    const GraphImageView image = graph_image_view_for_reader(*runtime);
    int32_t prepared_total = 0;
    int32_t result_code = 0;
#if SIMPLER_DFX
    auto &chip_swimlane = sched_chip_swimlane_[thread_idx];
    chip_swimlane.reset();
    chip_swimlane.chip_swimlane_enabled = chip_swimlane_level_ != ChipSwimlaneLevel::DISABLED;
#endif
    // All tagged entries are localized and queued before runtime_init_ready_.
    // M alone owns each popped Graph until its final publication returns.
    while (check_latched_sched_error(thread_idx, header, runtime) != LoopAction::BREAK_LOOP) {
        TaskId identity = TaskId::invalid();
        ChipTaskSlotState *slot = sched_->graph_prepare_queue.pop_tagged(&identity);
        if (slot == nullptr) break;
        if (slot->task_kind != TaskKind::GRAPH || slot->to_descriptor().task_id != identity) {
            fail_scheduler(runtime, thread_idx, SIMPLER_ERROR_INVALID_ARGS);
            result_code = -1;
            break;
        }
        while (check_latched_sched_error(thread_idx, header, runtime) != LoopAction::BREAK_LOOP) {
#if SIMPLER_DFX
            uint64_t start = chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES ? get_sys_cnt_aicpu() : 0;
            ++chip_swimlane.sched_loop_count;
#endif
            int32_t made = 0;
            const GraphMaterializeResult state =
                sched_->prepare_graph_task(*slot, image, thread_idx, GRAPH_MATERIALIZE_SLICE_TASKS, &made);
            if (check_latched_sched_error(thread_idx, header, runtime) == LoopAction::BREAK_LOOP) break;
            if ((state != GraphMaterializeResult::PENDING && state != GraphMaterializeResult::MATERIALIZED) ||
                (state == GraphMaterializeResult::PENDING && made <= 0)) {
                fail_scheduler(runtime, thread_idx, SIMPLER_ERROR_INVALID_ARGS);
                result_code = -1;
                break;
            }
            if (made > 0) {
                prepared_total += made;
                materialization_progress_.fetch_add(static_cast<uint64_t>(made), std::memory_order_release);
            }
#if SIMPLER_DFX
            if (start != 0) {
                chip_swimlane_aicpu_record_task_phase(
                    thread_idx, SchedPhaseKind::GraphPrepare, start, get_sys_cnt_aicpu(),
                    chip_swimlane.sched_loop_count, identity, static_cast<uint32_t>(made)
                );
            }
#endif
            if (state == GraphMaterializeResult::MATERIALIZED) break;
        }
        if (result_code < 0) break;
    }
    materialization_done_.store(true, std::memory_order_release);
#if SIMPLER_DFX
    if (chip_swimlane.chip_swimlane_enabled) {
        chip_swimlane_aicpu_flush(thread_idx, core_trackers_[thread_idx].core_ids(), 0);
        if (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES) {
            chip_swimlane_aicpu_flush_sched_phase_buffer(thread_idx);
        }
    }
    if (is_dump_args_enabled()) {
        dump_args_flush(thread_idx);
        dump_args_close_run(thread_idx);
    }
    if (is_pmu_enabled()) {
        pmu_aicpu_flush_buffers(thread_idx, core_trackers_[thread_idx].core_ids(), 0);
    }
#endif
    return result_code < 0 ? result_code : prepared_total;
}

int32_t SchedulerContext::resolve_and_dispatch(Runtime *runtime, int32_t thread_idx) {
    always_assert(sched_ != nullptr);
    CoreTracker &tracker = core_trackers_[thread_idx];

    SharedMemoryHeader *header = sched_->sm_header;
    if (!header) {
        LOG_ERROR("dispatch: header is null");
        return -1;
    }

    Handshake *hank = static_cast<Handshake *>(runtime->get_workers());

    LOG_INFO("Thread %d: dispatch starting with %d cores", thread_idx, core_trackers_[thread_idx].core_num());
    int32_t cur_thread_completed = 0;
    // Non-zero once a scheduler-hang timeout latches; returned in place of the
    // completed count so the caller still sees the negative error rc while the
    // shared end-of-loop flush below runs.
    int32_t timeout_rc = 0;
    int32_t idle_iterations = 0;
    int32_t last_progress_count = 0;
#if SIMPLER_DFX
    auto &chip_swimlane = sched_chip_swimlane_[thread_idx];
    chip_swimlane.reset();
    chip_swimlane.chip_swimlane_enabled = (chip_swimlane_level_ != ChipSwimlaneLevel::DISABLED);
#endif

    // PMU runs require single-issue dispatch — overlapping in-flight tasks
    // pollute per-task PMU counters, so skip the PENDING pre-load phase.
    // Cached at function scope: is_pmu_enabled() is extern "C" and the
    // compiler cannot hoist it across the dispatch loop on its own.
#if SIMPLER_DFX
    const bool pmu_active = is_pmu_enabled();
#else
    // PMU is definitionally off when profiling is compiled out; hard-set false
    // so dispatch keeps its overlapping (non-single-issue) fast path.
    constexpr bool pmu_active = false;
#endif

#if SIMPLER_DFX
    chip_swimlane.sched_start_ts = get_sys_cnt_aicpu();
#endif

#if SIMPLER_DFX
    // Queue-depth snapshot carried across the iteration boundary: each phase
    // emit consumes (phase_start_shared) and refreshes it with its own end
    // snapshot so the next phase's "at_start" equals the previous phase's
    // "at_end".
    //
    // CHIP_SWIMLANE_NUM_QUEUE_SHAPES (3) matches NUM_RESOURCE_SHAPES: AIC/AIV/MIX.
    //
    // **Hot-path cost discipline.** Shared depth (ChipReadyQueue::size) is two
    // atomic relaxed loads against cache lines that all peer sched threads also
    // write to (enqueue_pos and dequeue_pos bounce on every push + every pop).
    // With both phases emitting per iter that's cross-core loads × thousands of
    // iters per run, a measurable AICPU slowdown. Mitigation: lazy + per-iter
    // cached shared snapshot, refreshed at most once per iteration. The
    // complete-emit and dispatch-emit in the same iter both reuse the same
    // shared sample.
    static_assert(
        CHIP_SWIMLANE_NUM_QUEUE_SHAPES == NUM_RESOURCE_SHAPES,
        "queue snapshot width must match runtime resource shape count"
    );
    int16_t phase_start_shared[CHIP_SWIMLANE_NUM_QUEUE_SHAPES] = {0};
    int16_t iter_shared_snapshot[CHIP_SWIMLANE_NUM_QUEUE_SHAPES] = {0};
    bool iter_shared_sampled = false;
    auto get_or_sample_shared = [&]() -> const int16_t * {
        if (!iter_shared_sampled) {
            capture_shared_ready_depth(sched_, iter_shared_snapshot);
            iter_shared_sampled = true;
        }
        return iter_shared_snapshot;
    };
    auto capture_phase_end = [&](int16_t shared_out[CHIP_SWIMLANE_NUM_QUEUE_SHAPES]) {
        const int16_t *shared_cached = get_or_sample_shared();
        for (int s = 0; s < CHIP_SWIMLANE_NUM_QUEUE_SHAPES; s++)
            shared_out[s] = shared_cached[s];
    };
    // Queue-mutating phases (Complete / Dummy) push newly-ready consumers
    // straight into the shared ready_queues[] (the local-first buffer is gone),
    // so their end-of-phase shared depth differs from their start. Force a fresh
    // re-sample for those emits — this also refreshes the per-iter cache so the
    // next phase's start snapshot is not stale.
    auto capture_phase_end_fresh = [&](int16_t shared_out[CHIP_SWIMLANE_NUM_QUEUE_SHAPES]) {
        iter_shared_sampled = false;
        capture_phase_end(shared_out);
    };
    if (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES) {
        capture_phase_end(phase_start_shared);
    }
#endif

    // Wall-clock timestamp of the last completed task on this thread.
    // Updated on made_progress; consulted to decide whether the wall-clock
    // budget for declaring a scheduler hang has elapsed. Initialized to
    // "now" so the first budget cycle starts when this thread does, not at
    // an undefined value.
    uint64_t last_progress_ts = get_sys_cnt_aicpu();
    uint64_t observed_materialization = materialization_progress_.load(std::memory_order_acquire);
    // Per-device override latched once at worker init by simpler_aicpu_init
    // (InitArgs.scheduler_timeout_ms -> resident-SO global). 0 means no
    // override; fall back to the compile-time SCHEDULER_TIMEOUT_CYCLES.
    uint64_t scheduler_timeout_cycles = SCHEDULER_TIMEOUT_CYCLES;
    const int32_t scheduler_timeout_ms_override = get_scheduler_timeout_ms();
    if (scheduler_timeout_ms_override > 0) {
        scheduler_timeout_cycles =
            static_cast<uint64_t>(scheduler_timeout_ms_override) * PLATFORM_PROF_SYS_CNT_FREQ / 1000;
    }
    while (true) {
        const uint64_t prepared = materialization_progress_.load(std::memory_order_acquire);
        if (prepared != observed_materialization) {
            observed_materialization = prepared;
            last_progress_ts = get_sys_cnt_aicpu();
        }
        if (completed_.load(std::memory_order_acquire)) {
            break;
        }
        bool made_progress = false;
#if SIMPLER_DFX
        CYCLE_COUNT_START();
        chip_swimlane.sched_loop_count++;
        uint64_t _t0_phase = _t0;
        // Release is the only "no Complete/Dispatch bar" attribution we keep —
        // emitted with its own span in the idle branch below. Iterations that
        // only scan/poll show as blank gaps; the per-loop Poll/Scan bars (PR
        // #1079 debug overlay) were removed since "scheduler is polling when
        // there's nothing to do" carries no actionable signal.
        // Per-iter lazy shared-queue snapshot: first phase emit in this iter
        // pays the atomic-load cost, subsequent emits in the same iter reuse
        // the cached value. Reset here so we re-sample exactly once per iter
        // (or skip entirely on iters with no phase emit).
        iter_shared_sampled = false;
#endif
        int32_t task_count = 0;
        if (!tracker.has_any_running_cores()) {
            LoopAction action = check_exit_conditions(thread_idx, header, runtime, task_count);
            if (action == LoopAction::BREAK_LOOP) break;
        }

#if SIMPLER_DFX
        CYCLE_COUNT_LAP(chip_swimlane.sched_idle_cycle);
#endif

        // Phase 1: Check running cores for completion
        int32_t completed_this_turn = 0;

        bool try_completed = tracker.has_any_running_cores();
        LoopAction completion_action = LoopAction::NONE;
        if (try_completed) {
            completion_action = check_running_cores_for_completion(
                thread_idx, hank, completed_this_turn, cur_thread_completed, made_progress
            );
        }
        if (completed_this_turn > 0) {
#if SIMPLER_SCHED_PROFILING
            sched_->tasks_completed.fetch_add(completed_this_turn, std::memory_order_relaxed);
#endif
            int32_t prev = completed_tasks_.fetch_add(completed_this_turn, std::memory_order_relaxed);
            int32_t new_total = prev + completed_this_turn;
            last_progress_count = new_total;
            if (thread_idx == 0 && task_count > 0) {
                if (new_total <= PROGRESS_VERBOSE_THRESHOLD ||
                    new_total / PROGRESS_LOG_INTERVAL != prev / PROGRESS_LOG_INTERVAL || new_total >= task_count) {
                    LOG_INFO(
                        "progress: completed=%d total=%d (%.1f%%)", new_total, task_count,
                        100.0 * new_total / task_count
                    );
                }
            }
        }

        if (completion_action == LoopAction::BREAK_LOOP) {
            stop_failed_scheduler(runtime);
            break;
        }

        // Async deferred-completion polling and dependency-only (dummy /
        // predicate-failed) retirement both run on P, which owns every
        // completion→ready transition — the scheduler threads' loop stays purely
        // core-local (poll own COND, dispatch own cores) and never touches the
        // shared mailbox or dummy queue.

#if SIMPLER_DFX
        if (!try_completed) {
            CYCLE_COUNT_LAP(chip_swimlane.sched_idle_cycle);
        } else {
            CYCLE_COUNT_LAP(chip_swimlane.sched_complete_cycle);
            // Emit on any completion work this iteration — a finished slot OR
            // sub-block retires that did not finish a slot. The latter makes the
            // SPMD harvest tail visible (count field = blocks processed this
            // iteration; on a pure-retire iteration phase_complete_count is 0).
            if (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES &&
                (chip_swimlane.phase_complete_count > 0 || chip_swimlane.phase_subretire_count > 0)) {
                // Complete's release_fanin pushes newly-ready consumers into the
                // shared ready_queues[], so the end depth differs from the start.
                int16_t phase_end_shared[CHIP_SWIMLANE_NUM_QUEUE_SHAPES];
                capture_phase_end_fresh(phase_end_shared);
                chip_swimlane_aicpu_record_sched_phase(
                    thread_idx, SchedPhaseKind::Complete, _t0_phase, _t1, chip_swimlane.sched_loop_count,
                    chip_swimlane.phase_complete_count + chip_swimlane.phase_subretire_count, /*pop_hit=*/0,
                    /*pop_miss=*/0, phase_start_shared, phase_end_shared
                );
                for (int s = 0; s < CHIP_SWIMLANE_NUM_QUEUE_SHAPES; s++)
                    phase_start_shared[s] = phase_end_shared[s];
                _t0_phase = _t1;
                chip_swimlane.phase_complete_count = 0;
                chip_swimlane.phase_subretire_count = 0;
            }
        }
#endif

        bool try_pushed = false;

        // Phase 2 drain check
        if (drain_state_.sync_start_pending.load(std::memory_order_acquire) != 0) {
#if SIMPLER_DFX
            // The drain is otherwise a swimlane blind spot: the `continue` below skips
            // every phase record, and handle_drain_mode is uninstrumented. Time it here so
            // the sync_start stop-the-world window shows on the scheduler lane (one bar per
            // iteration that enters the drain; retries appear as multiple bars).
            uint64_t drain_t0 = (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES) ? get_sys_cnt_aicpu() : 0;
            uint64_t drain_stage_wall = 0;  // set by handle_drain_mode ONLY if this thread staged
            handle_drain_mode(thread_idx, &drain_stage_wall);
            // Record a Drain bar only when this thread actually did drain work (reached
            // stage_sync_start_cores). The many no-op entries — ack + availability-insufficient
            // reset or follower bail before stage_go — never stage, so they
            // would otherwise clutter the lane with zero-work drain(0) bars.
            if (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES && drain_stage_wall != 0) {
                chip_swimlane_aicpu_record_sched_phase(
                    thread_idx, SchedPhaseKind::Drain, drain_t0, get_sys_cnt_aicpu(), chip_swimlane.sched_loop_count,
                    static_cast<uint32_t>(drain_stage_wall)
                );
            }
#else
            handle_drain_mode(thread_idx);
#endif
            continue;
        }

        // Phase 3 (dependency-only dummy / predicate-failed retirement) runs on
        // the resolution thread P, not here — see run_resolution_thread.

        // Phase 4: MIX-strict-priority dispatch with phase-split and
        // cross-thread idle gating. See dispatch_ready_tasks for the policy.
#if SIMPLER_DFX
        uint64_t dispatch_t0 = (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES) ? get_sys_cnt_aicpu() : 0;
#endif
        if (dispatch_ready_tasks(thread_idx, tracker, pmu_active, made_progress, try_pushed) &&
            check_latched_sched_error(thread_idx, header, runtime) == LoopAction::BREAK_LOOP) {
            break;
        }
#if SIMPLER_DFX
        // Emit Dispatch IMMEDIATELY after dispatch_ready_tasks so its span
        // covers the actual publish work — not the trailing second-poll /
        // early-dispatch time. (Pre-redesign the Dispatch emit lived at iter
        // end with span extending past the second poll, which made finish_time
        // events from the second poll fall under the Dispatch bar rather than
        // a Complete bar of their own — confusing for trace consumers.)
        if (dispatch_t0 != 0 && chip_swimlane.phase_dispatch_count > 0) {
            uint64_t dispatch_t1 = get_sys_cnt_aicpu();
            uint64_t pop_hit_delta = chip_swimlane.pop_hit - chip_swimlane.pop_hit_at_last_emit;
            uint64_t pop_miss_delta = chip_swimlane.pop_miss - chip_swimlane.pop_miss_at_last_emit;
            debug_assert(pop_hit_delta < (1ULL << 32));
            debug_assert(pop_miss_delta < (1ULL << 32));
            int16_t phase_end_shared[CHIP_SWIMLANE_NUM_QUEUE_SHAPES];
            capture_phase_end(phase_end_shared);
            chip_swimlane_aicpu_record_sched_phase(
                thread_idx, SchedPhaseKind::Dispatch, _t0_phase, dispatch_t1, chip_swimlane.sched_loop_count,
                chip_swimlane.phase_dispatch_count, static_cast<uint32_t>(pop_hit_delta),
                static_cast<uint32_t>(pop_miss_delta), phase_start_shared, phase_end_shared
            );
            for (int s = 0; s < CHIP_SWIMLANE_NUM_QUEUE_SHAPES; s++) {
                phase_start_shared[s] = phase_end_shared[s];
            }
            _t0_phase = dispatch_t1;
            chip_swimlane.phase_dispatch_count = 0;
            chip_swimlane.pop_hit_at_last_emit = chip_swimlane.pop_hit;
            chip_swimlane.pop_miss_at_last_emit = chip_swimlane.pop_miss;
        }
#endif

        // Phase 4b: early-dispatch onto spare cores, mirroring the Phase 4 call
        // shape. try_early_dispatch owns its own gating (off-PMU, this
        // thread has a spare slot, no normal ready work queued) and updates
        // made_progress / try_pushed, so this is a single unconditional call — it
        // returns 0 without staging when gated out.
#if SIMPLER_DFX
        bool early_dispatch_record = chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES;
        uint64_t early_dispatch_t0 = early_dispatch_record ? get_sys_cnt_aicpu() : 0;
#endif
        const int32_t staged_count = try_early_dispatch(thread_idx, tracker, pmu_active, made_progress, try_pushed);
        if (staged_count < 0) {
            stop_failed_scheduler(runtime);
            break;
        }
#if SIMPLER_DFX
        // Emit an EarlyDispatch bar so a staging-dominated iteration is attributed
        // to early-dispatch rather than disappearing into a blank gap.
        if (early_dispatch_record && staged_count > 0) {
            uint64_t early_dispatch_t1 = get_sys_cnt_aicpu();
            chip_swimlane_aicpu_record_sched_phase(
                thread_idx, SchedPhaseKind::EarlyDispatch, early_dispatch_t0, early_dispatch_t1,
                sched_chip_swimlane_[thread_idx].sched_loop_count, static_cast<uint32_t>(staged_count)
            );
            // prepare_block_for_dispatch bumped phase_dispatch_count while staging;
            // those blocks belong to this EarlyDispatch bar, so clear the counter
            // before it leaks into the next Dispatch bar.
            sched_chip_swimlane_[thread_idx].phase_dispatch_count = 0;
            // Advance _t0_phase so the next phase bar starts at the EarlyDispatch
            // end, not before it (otherwise their spans overlap and the
            // outer-phase mutual-exclusion breaks).
            _t0_phase = early_dispatch_t1;
        }
#endif

#if SIMPLER_DFX
        // Cycle-counter LAP for the iter tail. Dispatch's emit moved earlier
        // (see Phase 4 above) so this branch only routes the time accumulator.
        if (!try_pushed) {
            CYCLE_COUNT_LAP(chip_swimlane.sched_idle_cycle);
        } else {
            CYCLE_COUNT_LAP(chip_swimlane.sched_dispatch_cycle);
        }
#endif

#if !SIMPLER_DFX
        (void)try_completed;
        (void)try_pushed;
#endif

        if (made_progress) {
            idle_iterations = 0;
            last_progress_ts = get_sys_cnt_aicpu();
        } else {
            // Polling: no deferred producer-release phase to drain on an idle pass.
            idle_iterations++;

            if (idle_iterations % FATAL_ERROR_CHECK_INTERVAL == 0) {
                LoopAction action = check_idle_fatal_error(thread_idx, header, runtime);
                if (action == LoopAction::BREAK_LOOP) break;
            }

            if (idle_iterations % STALL_LOG_INTERVAL == 0) {
                log_stall_diagnostics(
                    thread_idx, total_tasks_, idle_iterations, last_progress_count, StallDumpReport::Periodic
                );
            }
            // Wall-clock budget gate, with two fatal-latch branches:
            //
            // 1. Self owns a RUNNING task — first-hand evidence the
            //    dispatch is stuck. Latch.
            // 2. No thread anywhere owns a RUNNING task AND tasks remain
            //    unfinished — the system is in a pre-dispatch / WAIT-only
            //    deadlock (e.g. dependency cycle). Ownerless idle threads
            //    are the only observers; let this one latch on the global
            //    evidence (`completed_tasks_ < total_tasks_` and
            //    `no_thread_owns_running_task()`).
            //
            // Otherwise: a sibling thread owns a RUNNING task but hasn't
            // hit its own budget yet (typical distributed startup-skew
            // case) — refresh last_progress_ts and keep spinning. The
            // STALL diagnostic above still fires periodically so
            // observability is preserved.
            if (get_sys_cnt_aicpu() - last_progress_ts > scheduler_timeout_cycles) {
                bool self_owns = self_owns_running_task(thread_idx);
                bool global_stuck =
                    !self_owns &&
                    (!materialization_done_.load(std::memory_order_acquire) ||
                     (total_tasks_ > 0 && completed_tasks_.load(std::memory_order_relaxed) < total_tasks_)) &&
                    no_thread_owns_running_task();
                if (self_owns || global_stuck) {
                    // Latch the error + emergency_shutdown, then break to the
                    // shared end-of-loop cleanup so the diagnostic buffers get
                    // flushed to the host. An early return here would strand the
                    // stuck task's already-dumped inputs and every completed
                    // task's in/out records in the unflushed per-thread dump
                    // buffer — exactly the state we need to triage the hang.
                    timeout_rc = handle_timeout_exit(
                        thread_idx, header, runtime, idle_iterations, last_progress_count
#if SIMPLER_DFX
                        ,
                        chip_swimlane.sched_start_ts
#endif
                    );
                    break;
                }
                last_progress_ts = get_sys_cnt_aicpu();
            }
            SPIN_WAIT_HINT();
#if SIMPLER_DFX
            CYCLE_COUNT_LAP(chip_swimlane.sched_idle_cycle);
            // _t0_phase advances through idle laps so the next emitted
            // COMPLETE/DISPATCH bar starts at the iter it actually ran in, not
            // at the start of the preceding idle stretch. The idle/poll time
            // itself is attributed by the activity-fill below — no blanks.
            if (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES) {
                _t0_phase = _t1;
            }
#endif
        }
    }

    // Polling: no deferred producer-release batch to drain at loop exit.

#if SIMPLER_DFX
    // Final-drain: emit any pop_hit / pop_miss accrued since the last
    // dispatch emit (typically the trailing idle loops while waiting for the
    // last in-flight tasks to complete) as a zero-duration synthetic dispatch record so
    // sum(record.pop_*) reconciles with the run-cumulative counter.
    // Gate on SCHED_PHASES — at lower levels the phase buffer is never
    // flushed (see below), so writing this record would be wasted work.
    if (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES) {
        uint64_t final_pop_hit_delta = chip_swimlane.pop_hit - chip_swimlane.pop_hit_at_last_emit;
        uint64_t final_pop_miss_delta = chip_swimlane.pop_miss - chip_swimlane.pop_miss_at_last_emit;
        debug_assert(final_pop_hit_delta < (1ULL << 32));
        debug_assert(final_pop_miss_delta < (1ULL << 32));
        if (final_pop_hit_delta != 0 || final_pop_miss_delta != 0) {
            uint64_t t_now = get_sys_cnt_aicpu();
            int16_t phase_end_shared[CHIP_SWIMLANE_NUM_QUEUE_SHAPES];
            capture_phase_end(phase_end_shared);
            chip_swimlane_aicpu_record_sched_phase(
                thread_idx, SchedPhaseKind::Dispatch, t_now, t_now, chip_swimlane.sched_loop_count, 0,
                static_cast<uint32_t>(final_pop_hit_delta), static_cast<uint32_t>(final_pop_miss_delta),
                phase_end_shared, phase_end_shared
            );
            chip_swimlane.pop_hit_at_last_emit = chip_swimlane.pop_hit;
            chip_swimlane.pop_miss_at_last_emit = chip_swimlane.pop_miss;
        }
    }
    log_chip_swimlane_summary(thread_idx, cur_thread_completed);
#endif

#if SIMPLER_DFX
    if (chip_swimlane.chip_swimlane_enabled) {
        chip_swimlane_aicpu_flush(
            thread_idx, core_trackers_[thread_idx].core_ids(), core_trackers_[thread_idx].core_num()
        );
        if (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES) {
            chip_swimlane_aicpu_flush_sched_phase_buffer(thread_idx);
        }
    }
#endif
#if SIMPLER_DFX
    if (is_dump_args_enabled()) {
        dump_args_flush(thread_idx);
        // After this lane's last flush, so the settled counts include every
        // record it will ever publish. One producer per dump thread, and this
        // is the thread that owns this one; a thread reaches exactly one of
        // these exits, so no lane is settled twice.
        dump_args_close_run(thread_idx);
    }
#endif
#if SIMPLER_DFX
    if (is_pmu_enabled()) {
        pmu_aicpu_flush_buffers(
            thread_idx, core_trackers_[thread_idx].core_ids(), core_trackers_[thread_idx].core_num()
        );
    }
#endif

    return timeout_rc != 0 ? timeout_rc : cur_thread_completed;
}
