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
#include "scheduler_context.h"

#include <algorithm>
#include <cinttypes>

#include "common/unified_log.h"
#include "aicpu/device_time.h"
#include "aicpu/platform_regs.h"
#include "common/chip_swimlane_profiling.h"
#include "common/memory_barrier.h"
#include "common/platform_config.h"
#include "runtime_core.h"
#include "runtime.h"
#include "spin_hint.h"

// Performance profiling headers
#include "aicpu/chip_swimlane_collector_aicpu.h"
#include "aicpu/pmu_collector_aicpu.h"
#include "aicpu/args_dump_aicpu.h"

// =============================================================================
// Dual-slot state machine helpers
// =============================================================================

namespace {
inline constexpr int32_t DEFERRED_RELEASE_CAP = 256;
}

// Pure function: read register result -> SlotTransition (no side effects).
SlotTransition SchedulerContext::decide_slot_transition(
    int32_t reg_task_id, int32_t reg_state, int32_t running_id, int32_t pending_id, bool pending_gated
) {
    SlotTransition t;
    if (pending_id != AICPU_TASK_INVALID && reg_task_id == pending_id) {
        t.matched = true;
        t.running_done = true;  // Serial execution: pending event implies running done
        t.running_freed = true;
        t.pending_freed = true;
        if (reg_state == TASK_FIN_STATE) {
            t.pending_done = true;  // Case 1: pending FIN
        }
        // else: Case 2: pending ACK (pending_done stays false)
    } else if (reg_task_id == running_id) {
        if (reg_state == TASK_FIN_STATE) {
            if (pending_id == AICPU_TASK_INVALID) {
                // Case 3.2: running FIN, no pending -> core goes idle
                t.matched = true;
                t.running_done = true;
                t.running_freed = true;
            } else if (pending_gated) {
                // Case 3.3: running FIN, pending is a EARLY-DISPATCH GATED task. The
                // Case 3.1 "wait for the pending's ack" shortcut assumes the AICore
                // immediately runs the pending task; a gated task instead spins on
                // its doorbell and never acks until its producer completes — and
                // that producer's completion depends on collecting THIS running FIN.
                // Waiting would deadlock. Complete the running FIN now and promote
                // the gated task (it then skip-gates until its doorbell). pending is
                // NOT freed (it promotes, not retires) so the bitmap update keeps the
                // core off-limits — no second gated block, no doorbell overwrite.
                t.matched = true;
                t.running_done = true;
                t.running_freed = true;
            }
            // Case 3.1: running FIN, NON-gated pending exists -> skip (transient
            // state). Case 1/2 (pending ack/FIN) completes running implicitly.
        } else {
            // Case 4: running ACK -- only pending_freed (slot now hardware-latched)
            t.matched = true;
            t.pending_freed = true;
        }
    }
    return t;
}

// Complete one slot's task: subtask counting, mixed completion, deferred release, profiling.
LoopAction SchedulerContext::complete_slot_task(
    ChipTaskSlotState &slot_state, int32_t expected_reg_task_id, [[maybe_unused]] SubtaskSlot subslot,
    [[maybe_unused]] int32_t thread_idx, int32_t core_id, Handshake *hank, int32_t &completed_this_turn,
    ChipTaskSlotState *deferred_release_slot_states[], int32_t &deferred_release_count
#if SIMPLER_DFX
    ,
    uint64_t dispatch_ts, uint64_t finish_ts
#endif
) {
#if SIMPLER_DFX
    auto &chip_swimlane = sched_chip_swimlane_[thread_idx];
#else
    (void)hank;
#endif
    // MPSC fast-path is opt-in per task: only tasks with at least one subtask
    // that registered a deferred condition route through the mailbox. Pure
    // non-deferred tasks complete inline on this thread (matching pre-MPSC
    // behavior — keeps the common case parallelized across scheduler threads
    // instead of serializing through the single consumer). The
    // deferred-completion flag on slot_state is the discriminator; it's set
    // (release) before on_subtask_complete and read (acquire) after, so the
    // last subtask sees flag writes from any earlier subtask of the same task.
    AICoreCompletionMailbox *mailbox = rt_ != nullptr ? rt_->aicore_mailbox : nullptr;
    bool defer_completion_to_consumer = false;

    if (slot_state.payload != nullptr) {
        volatile DeferredCompletionSlab *deferred_slab = &deferred_slab_per_core_[core_id][expected_reg_task_id & 1];
        const int32_t raw_error = deferred_slab->error_code;
        if (raw_error != SIMPLER_ERROR_NONE) {
            const int32_t slab_err = kernel_validation::code(raw_error);
            // Publish the primary fatal before diagnostics: a concurrent tensor
            // timeout must not win after this completion has reported failure.
            // Preserve a scheduler error that was already observed before us.
            const int32_t prior_sched_error = sched_->sm_header->sched_error_code.load(std::memory_order_acquire);
            const int32_t primary_error = prior_sched_error == SIMPLER_ERROR_NONE ? slab_err : prior_sched_error;
            int32_t expected = SIMPLER_ERROR_NONE;
            if (sched_->sm_header->orch_error_code.compare_exchange_strong(
                    expected, primary_error, std::memory_order_acq_rel, std::memory_order_acquire
                )) {
                if (prior_sched_error == SIMPLER_ERROR_NONE && is_kernel_error(slab_err)) {
                    kernel_validation::capture(
                        sched_->sm_header->kernel_failure, raw_error, TaskId::to_uint64(slot_state.task->task_id),
                        slot_state.task->kernel_id[static_cast<int32_t>(subslot)],
                        payload_per_core_[core_id][expected_reg_task_id & 1].local_context.block_idx,
                        deferred_slab->kernel_error_detail
                    );
                }
                LOG_ERROR(
                    "Kernel failure: code=%d task=0x%llx func=%d block=%d core=%d primary_code=%d", slab_err,
                    (unsigned long long)TaskId::to_uint64(slot_state.task->task_id),
                    slot_state.task->kernel_id[static_cast<int32_t>(subslot)],
                    payload_per_core_[core_id][expected_reg_task_id & 1].local_context.block_idx, core_id, primary_error
                );
            }
            handle_failure(thread_idx, simpler::tmr::LocalSchedulerFailure{sched_->sm_header, slab_err});
            return LoopAction::BREAK_LOOP;
        }

        uint32_t cond_count = deferred_slab->count;
        if (cond_count > MAX_COMPLETIONS_PER_TASK) {
            handle_failure(
                thread_idx,
                simpler::tmr::LocalSchedulerFailure{sched_->sm_header, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED}
            );
            return LoopAction::BREAK_LOOP;
        }

        if (cond_count > 0) {
            // Publish "this task is deferred" before on_subtask_complete so the
            // acq_rel fetch_add inside on_subtask_complete makes the flag
            // visible to whichever subtask sees task_complete=true (which may
            // be this thread or a later one).
            slot_state.mark_any_subtask_deferred();

            const TaskId token = slot_state.task->task_id;
            for (uint32_t i = 0; i < cond_count; ++i) {
                volatile DeferredCompletionEntry *e = &deferred_slab->entries[i];
                while (!mailbox->try_push_condition(
                    token, e->addr, e->backend_cookie, e->expected_value, e->engine, e->completion_type
                )) {
                    if (completed_.load(std::memory_order_acquire)) {
                        // The consumer may already have stopped. Keep only the
                        // unforwarded suffix for error-path drain after every
                        // producer joins; the prefix is now owned by the mailbox.
                        for (uint32_t j = i; j < cond_count; ++j) {
                            const volatile auto &source = deferred_slab->entries[j];
                            volatile auto &target = deferred_slab->entries[j - i];
                            target.addr = source.addr;
                            target.backend_cookie = source.backend_cookie;
                            target.expected_value = source.expected_value;
                            target.engine = source.engine;
                            target.completion_type = source.completion_type;
                            target._pad = 0;
                        }
                        deferred_slab->count = cond_count - i;
                        return LoopAction::BREAK_LOOP;
                    }
                    sched_->async_wait_list.mpsc_skipped_count.fetch_add(1, std::memory_order_relaxed);
                    SPIN_WAIT_HINT();
                }
            }
            // Re-clear for the next reuse of this (core, buf) slot. Done here — on
            // the hot cache line we just read — instead of on every dispatch, since
            // only a deferred task (count > 0) ever dirties it. error_code needs no
            // reset: a non-NONE code aborted the run above.
            deferred_slab->count = 0;
        }
    }

    bool task_complete = sched_->on_subtask_complete(slot_state);

#if SIMPLER_DFX
    // Sub-block retire that did not finish the slot: record it so the poll
    // iteration becomes visible on the scheduler lane (the SPMD harvest tail).
    if (!task_complete && chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES) {
        chip_swimlane.phase_subretire_count++;
    }
#endif

    if (task_complete && slot_state.payload != nullptr && slot_state.has_any_subtask_deferred()) {
        // Some subtask of this task registered conditions; finish the
        // registration by handing the slot_state off to the consumer.
        while (!mailbox->try_push_normal_done(slot_state.task->task_id, reinterpret_cast<uint64_t>(&slot_state))) {
            if (completed_.load(std::memory_order_acquire)) return LoopAction::BREAK_LOOP;
            sched_->async_wait_list.mpsc_skipped_count.fetch_add(1, std::memory_order_relaxed);
            SPIN_WAIT_HINT();
        }
        defer_completion_to_consumer = true;
    }

    if (task_complete && !defer_completion_to_consumer) {
#if SIMPLER_DFX
        if (is_dump_args_enabled()) {
            dump_args_for_task<SUBTASK_SLOT_COUNT>(
                thread_idx, *slot_state.task, *slot_state.payload, slot_state.active_mask,
                ArgsDumpStage::AFTER_COMPLETION, [this](int32_t func_id) {
                    return get_function_bin_addr(func_id);
                }
            );
        }
#endif
#if SIMPLER_DFX
        // Time Resolve (walk the consumer list, decrement each consumer's
        // fanin, push the newly-ready ones, ring doorbells for early-dispatch
        // hits) so it renders as a child bar nested inside this iteration's
        // Complete bar. The 1 µs floor below filters out the ~88% of tasks
        // with 1-2 consumers (~500 ns Resolve) so only the long broadcast /
        // reduction walks stand out on the lane.
        uint64_t resolve_t0 = (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES) ? get_sys_cnt_aicpu() : 0;
#endif
        // [[maybe_unused]] silences -Werror=unused-but-set-variable on the
        // profiling-flags-smoke build path where SIMPLER_DFX is OFF and
        // the Resolve emit below is excluded.
        [[maybe_unused]] uint32_t consumers_resolved = 0;
#if SIMPLER_SCHED_PROFILING
        // SCHED_PROFILING variant takes thread_idx for its per-thread atomic
        // counter side-effects (g_sched_*_atomic_count[thread_idx], consumed
        // by the otc_* log lines). It returns CompletionStats whose
        // `fanout_edges` is the consumer-walk count.
        consumers_resolved = sched_->on_task_complete(slot_state, thread_idx).fanout_edges;
#else
        consumers_resolved = sched_->on_task_complete(slot_state);
#endif
#if SIMPLER_DFX
        if (resolve_t0 != 0) {
            uint64_t resolve_t1 = get_sys_cnt_aicpu();
            // Filter: drop Resolve bars under 1 µs so the lane shows only
            // resolves that did meaningful work (high consumer counts or
            // doorbells). 50 cycles @ 50 MHz = 1 µs (PLATFORM_PROF_SYS_CNT_FREQ
            // is the device sys-cnt frequency).
            constexpr uint64_t RESOLVE_EMIT_MIN_CYCLES = PLATFORM_PROF_SYS_CNT_FREQ / 1'000'000;  // 1 µs
            if (resolve_t1 - resolve_t0 >= RESOLVE_EMIT_MIN_CYCLES) {
                chip_swimlane_aicpu_record_sched_phase(
                    thread_idx, SchedPhaseKind::Resolve, resolve_t0, resolve_t1, chip_swimlane.sched_loop_count,
                    consumers_resolved
                );
            }
        }
        chip_swimlane.phase_complete_count++;
#endif
        if (deferred_release_count < DEFERRED_RELEASE_CAP) {
            deferred_release_slot_states[deferred_release_count++] = &slot_state;
        } else {
            while (deferred_release_count > 0) {
#if SIMPLER_SCHED_PROFILING
                // SCHED_PROFILING variant takes thread_idx for the per-thread
                // atomic counter side-effects. The return value is unused.
                (void)sched_->on_task_release(*deferred_release_slot_states[--deferred_release_count], thread_idx);
#else
                sched_->on_task_release(*deferred_release_slot_states[--deferred_release_count]);
#endif
            }
            deferred_release_slot_states[deferred_release_count++] = &slot_state;
        }
        completed_this_turn++;
    }

#if SIMPLER_DFX
    // Level gate: at TASK_TIMING (level=1) the AICore record alone carries
    // {start, end, task_token}, host resolves func_id/core_type from
    // dep_gen / per-core mapping, and AICPU has nothing to write. Only at
    // SCHEDULE_TIMING (level=2) and above does AICPU contribute dispatch/finish
    // timestamps via complete_task. Bypassing here saves the per-completion
    // hot-path cost (counter inc + ring lookup + record store + wmb + buffer
    // rotation bookkeeping) for runs that only want AICore timing.
    if (chip_swimlane.chip_swimlane_enabled && chip_swimlane_level_ >= ChipSwimlaneLevel::SCHEDULE_TIMING) {
#if SIMPLER_SCHED_PROFILING
        uint64_t t_perf_start = get_sys_cnt_aicpu();
#endif

        if (chip_swimlane_aicpu_complete_task(
                core_id, thread_idx, static_cast<uint32_t>(expected_reg_task_id), dispatch_ts, finish_ts
            ) != 0) {
            LOG_ERROR(
                "Core %d: chip_swimlane_aicpu_complete_task failed for task 0x%" PRIx64, core_id,
                TaskId::to_uint64(slot_state.task->task_id)
            );
        }
#if SIMPLER_SCHED_PROFILING
        chip_swimlane.sched_complete_perf_cycle += (get_sys_cnt_aicpu() - t_perf_start);
#endif
    }

    if (is_pmu_enabled()) {
        pmu_aicpu_record_task(
            core_id, thread_idx, slot_state.task->task_id, slot_state.task->kernel_id[static_cast<int32_t>(subslot)],
            hank[core_id].core_type
        );
    }
#endif
    return LoopAction::NONE;
}

// Promote pending slot data to running slot. Clears pending fields.
void SchedulerContext::promote_pending_to_running(CoreExecState &core) {
    core.running_slot_state = core.pending_slot_state;
    core.running_reg_task_id = core.pending_reg_task_id;
    core.running_subslot = core.pending_subslot;
#if SIMPLER_DFX
    core.running_dispatch_timestamp = core.pending_dispatch_timestamp;
#endif
    core.pending_slot_state = nullptr;
    core.pending_reg_task_id = AICPU_TASK_INVALID;
}

// Clear running slot (core becomes idle).
void SchedulerContext::clear_running_slot(CoreExecState &core) {
    core.running_slot_state = nullptr;
    core.running_reg_task_id = AICPU_TASK_INVALID;
}

LoopAction SchedulerContext::check_running_cores_for_completion(
    int32_t thread_idx, Handshake *hank, int32_t &completed_this_turn, int32_t &cur_thread_completed,
    bool &made_progress, ChipTaskSlotState *deferred_release_slot_states[], int32_t &deferred_release_count
) {
#if SIMPLER_SCHED_PROFILING
    auto &chip_swimlane = sched_chip_swimlane_[thread_idx];
#endif
    CoreTracker &tracker = core_trackers_[thread_idx];
    bool released_core = false;
    auto running_core_states = tracker.get_all_running_cores();
    while (running_core_states.has_value()) {
        int32_t bit_pos = running_core_states.pop_first();
        int32_t core_id = tracker.get_core_id_by_offset(bit_pos);
        CoreExecState &core = core_exec_states_[core_id];

        // Skip gated early-dispatch cores. A STAGED task is parked on this core
        // waiting for its doorbell — it physically cannot ACK/FIN yet, so
        // reading its COND (MMIO, and the core is hot-spinning on its own SPR)
        // every poll is pure waste that drags out the completion phase. The
        // doorbell (try_early_dispatch_release) flips early_dispatch_state to DISPATCHED, at
        // which point the core becomes pollable again and its FIN is caught.
        // Cheap cacheable load; no MMIO. Pending slot is empty while gated.
        {
            ChipTaskSlotState *rs = core.running_slot_state;
            if (rs != nullptr && rs->payload != nullptr &&
                rs->payload->early_dispatch_state.load(std::memory_order_relaxed) == EARLY_DISPATCH_STAGING) {
                continue;
            }
        }

        // --- Judgment phase: read register, derive transition ---
        // Use the precomputed cond_ptr (resolved once in handshake) to skip
        // the reg_offset switch and reg_addr addition on every poll.
        // reg_load_acquire makes this an atomic acquire under __CPU_SIM so it
        // pairs with the AICore's release store of the FIN (without it the sim
        // poll races the FIN publish and can miss it); on hardware it is the
        // same plain volatile load the bare deref used to be.
        uint64_t reg_val = static_cast<uint64_t>(reg_load_acquire(core.cond_ptr));
        // ARM64 allows Device-nGnRnE -> Normal-cacheable load reorder; the
        // rmb() pins any AICore-published cacheable reads downstream of the
        // FIN observation. Replaces the post-`__sync_synchronize` that the
        // old read_reg() helper carried implicitly.
        rmb();
        int32_t reg_task_id = EXTRACT_TASK_ID(reg_val);
        int32_t reg_state = EXTRACT_TASK_STATE(reg_val);

#if SIMPLER_SCHED_PROFILING
        if (chip_swimlane.chip_swimlane_enabled) {
            chip_swimlane.complete_probe_count++;
        }
#endif

        // A pending task is "gated" when it is an early-dispatch pre-stage still parked on
        // its doorbell: it will not ack on the producer's FIN, so the Case 3.1 wait-for-
        // pending-ack shortcut would deadlock. Detect it so decide_slot_transition completes
        // the running FIN and PROMOTES it (Case 3.3) instead.
        //
        // "Gated" is "not yet launched (rung)", which is NOT the same as
        // early_dispatch_state. STAGING covers the pre-release window. But a sync_start block
        // stays gated even AFTER its producer releases (early_dispatch_state STAGING ->
        // DISPATCHED): the cohort is not rung until the rendezvous has assembled EVERY core
        // into a running slot, and this pending block (being promoted now) is by definition
        // not yet counted, so the ring has not fired and it is still gated. Classifying it by
        // STAGING alone would, once the producer's release beats the last promotion, treat it
        // as a normal task and wait for an ack that never comes -> deadlock (the
        // nondeterministic sync_start stall).
        uint8_t pending_ss =
            (core.pending_slot_state != nullptr && core.pending_slot_state->payload != nullptr) ?
                core.pending_slot_state->payload->early_dispatch_state.load(std::memory_order_relaxed) :
                static_cast<uint8_t>(EARLY_DISPATCH_NONE);
        bool pending_gated =
            (core.pending_slot_state != nullptr && core.pending_slot_state->payload != nullptr &&
             (pending_ss == EARLY_DISPATCH_STAGING ||
              (pending_ss == EARLY_DISPATCH_DISPATCHED && core.pending_slot_state->task_attrs.requires_sync_start())));
        SlotTransition t = decide_slot_transition(
            reg_task_id, reg_state, core.running_reg_task_id, core.pending_reg_task_id, pending_gated
        );
        if (!t.matched) continue;

#if SIMPLER_SCHED_PROFILING
        if (chip_swimlane.chip_swimlane_enabled && (t.running_done || t.pending_done)) {
            chip_swimlane.complete_hit_count++;
        }
#endif

#if SIMPLER_DFX
        // Capture finish_ts at the FIN observation point — right after rmb()
        // above pinned the cacheable AICore reads downstream of the register
        // load, and BEFORE any fanin / deferred-release work. Anything later
        // (slot transition apply, complete_slot_task fanin processing) would
        // charge AICPU completion-processing cost to the (end → finish)
        // span, masking the actual FIN-delivery latency.
        uint64_t finish_ts = 0;
        if (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHEDULE_TIMING && (t.pending_done || t.running_done)) {
            finish_ts = get_sys_cnt_aicpu();
        }
#endif

#if SIMPLER_DFX
        // Release an ACK-gated AICore swimlane buffer only after capturing the
        // FIN observation timestamp. Publishing the retained buffer can do
        // deferred-release work, which must not be charged to (end -> finish).
        if (chip_swimlane_level_ != ChipSwimlaneLevel::DISABLED) {
            chip_swimlane_aicpu_on_aicore_ack(core_id, thread_idx, static_cast<uint32_t>(reg_task_id));
        }
#endif

        // --- Apply phase: execute actions based on transition ---

        // 1. Complete finished tasks (capture pointers before modifying core state)
        if (t.pending_done) {
            // Task-timing finish: latest FIN observation for a tagged task, folded
            // as max. Sampled after the rmb above and before complete_slot_task runs
            // fanin / deferred-completion (which may also clear pending_slot_state),
            // matching L2's finish_time point. Independent of chip swimlane level, so
            // it works in SIMPLER_DFX=0 builds; untagged tasks pay only the compare.
            if (core.pending_slot_state->task_attrs.is_timed()) {
                aicpu_task_timing_finish(core.pending_slot_state->task_attrs.timing_slot(), thread_idx);
            }
            const LoopAction action = complete_slot_task(
                *core.pending_slot_state, core.pending_reg_task_id, core.pending_subslot, thread_idx, core_id, hank,
                completed_this_turn, deferred_release_slot_states, deferred_release_count
#if SIMPLER_DFX
                ,
                core.pending_dispatch_timestamp, finish_ts
#endif
            );
            cur_thread_completed++;
            if (action == LoopAction::BREAK_LOOP) return action;
        }
        if (t.running_done) {
            if (core.running_slot_state->task_attrs.is_timed()) {
                aicpu_task_timing_finish(core.running_slot_state->task_attrs.timing_slot(), thread_idx);
            }
            const LoopAction action = complete_slot_task(
                *core.running_slot_state, core.running_reg_task_id, core.running_subslot, thread_idx, core_id, hank,
                completed_this_turn, deferred_release_slot_states, deferred_release_count
#if SIMPLER_DFX
                ,
                core.running_dispatch_timestamp, finish_ts
#endif
            );
            cur_thread_completed++;
            if (action == LoopAction::BREAK_LOOP) return action;
        }

        // 2. Update slot data
        if (t.running_freed) {
            if (core.pending_slot_state != nullptr && !t.pending_done) {
                // A gated sync_start block promoting into the running slot advances the
                // rendezvous. Capture that BEFORE promote nulls the pending fields; after
                // it lands, bump running_slot_count and ring iff this was the block that
                // completed the cohort (and the producer already released).
                ChipTaskSlotState *promoted = core.pending_slot_state;
                bool sync_start_promote = pending_gated && promoted->task_attrs.requires_sync_start();
                promote_pending_to_running(core);  // Case 2 or Case 3 (with pending)
                if (sync_start_promote) {
                    promoted->payload->running_slot_count.fetch_add(1, std::memory_order_seq_cst);
                    if (sched_->try_launch_sync_start_cohort(*promoted)) {
                        sched_->propagate_dispatch_fanin(*promoted);
                    }
                }
            } else {
                clear_running_slot(core);  // Case 1 or Case 3 (no pending)
                if (t.pending_done) {
                    // Case 1: pending FIN observed directly -- clear stale pending fields.
                    // Without this, pending_reg_task_id retains a stale value that blocks
                    // clear_pending_occupied and permanently degrades pipelining.
                    core.pending_slot_state = nullptr;
                    core.pending_reg_task_id = AICPU_TASK_INVALID;
                }
            }
        }

        // 3. Update tracker bitmap
        bool is_idle = (core.running_reg_task_id == AICPU_TASK_INVALID);
        if (is_idle) {
            released_core = true;
            tracker.change_core_state(bit_pos);       // Mark idle
            tracker.clear_pending_occupied(bit_pos);  // Idle safeguard: no payload to protect
        } else if (t.pending_freed && core.pending_reg_task_id == AICPU_TASK_INVALID) {
            // Case 4 (running ACK) or Case 2 (pending ACK): clear pending_occupied only
            // when no pending task is currently held. Otherwise pending slot is occupied
            // by a pre-loaded task and must stay protected.
            tracker.clear_pending_occupied(bit_pos);
        }

        // 4. Progress signal (only when running task completes)
        if (t.running_done) {
            made_progress = true;
        }
    }
    if (released_core) publish_idle_cores(thread_idx);
    return LoopAction::NONE;
}

// =============================================================================
// sync_start drain protocol
// =============================================================================

CoreTracker::BitStates
SchedulerContext::compute_local_ready_slots(int32_t owner, ResourceShape shape, LaneMask lanes) const {
    const CoreTracker &tracker = core_trackers_[owner];
    if (shape == ResourceShape::MIX) {
        return tracker.get_mix_running_cluster_offset_states(lanes);
    }
    return tracker.get_idle_core_offset_states(shape);
}

bool SchedulerContext::has_local_gated_work(int32_t owner) const {
    const CoreTracker &tracker = core_trackers_[owner];
    CoreTracker::BitStates busy = tracker.get_all_running_cores();
    while (busy.has_value()) {
        int32_t offset = busy.pop_first();
        const CoreExecState &core = core_exec_states_[tracker.get_core_id_by_offset(offset)];
        if (core.running_slot_state->payload->early_dispatch_state.load(std::memory_order_acquire) ==
            EARLY_DISPATCH_STAGING) {
            return true;
        }
        if (core.pending_slot_state != nullptr &&
            core.pending_slot_state->payload->early_dispatch_state.load(std::memory_order_acquire) ==
                EARLY_DISPATCH_STAGING) {
            return true;
        }
    }
    return false;
}

bool SchedulerContext::enter_ready_drain(int32_t owner, ChipTaskSlotState *slot_state, int32_t block_num) {
    int32_t expected = 0;
    if (!drain_state_.sync_start_pending.compare_exchange_strong(
            expected, -1, std::memory_order_acquire, std::memory_order_relaxed
        )) {
        return false;
    }

    install_ready_drain(owner, slot_state, block_num);
    return true;
}

// The caller owns the gate and the published MIX head through dequeue.
void SchedulerContext::pop_reserved_mix(int32_t owner, ChipTaskSlotState *slot) {
    CapturedReadySlot entry;
    const int got = pop_ready_tasks_batch(sched_->ready_sync_queues, ResourceShape::MIX, owner, &entry, 1);
    always_assert(got == 1 && entry.ptr() == slot);
}

// The caller holds sync_start_pending at -1. Publish the descriptor before releasing waiters.
void SchedulerContext::install_ready_drain(
    int32_t owner, ChipTaskSlotState *slot_state, int32_t block_num, bool defer_mix_pop
) {
    uint64_t next_attempt = sync_start_drain_next_attempt(drain_state_.drain_attempt.load(std::memory_order_relaxed));
    drain_state_.drain_attempt.store(next_attempt, std::memory_order_release);
    drain_state_.pending_task.store(slot_state, std::memory_order_release);
    drain_state_.drain_stage_go.store(0, std::memory_order_relaxed);
    drain_state_.drain_stage_done_mask.store(0, std::memory_order_relaxed);
    drain_state_.drain_running_staged.store(0, std::memory_order_relaxed);

    always_assert(slot_state->task_attrs.requires_sync_start() && block_num > 0);
    always_assert(slot_state->next_block_idx.load(std::memory_order_acquire) == 0);
    always_assert(active_sched_threads_ > 0 && active_sched_threads_ <= MAX_AICPU_THREADS);
    if (has_local_gated_work(owner)) {
        if (defer_mix_pop) pop_reserved_mix(owner, slot_state);
        // Hand ownership to the capacity drain without acquiring the gate a second time.
        drain_state_.sync_start_pending.store(block_num, std::memory_order_release);
        return;
    }

    ResourceShape shape = slot_state->active_mask.to_shape();
    LaneMask lanes = slot_state->active_mask;
    ready_wave_.deferred_mix_pop = defer_mix_pop;
    ready_wave_.block_num = block_num;
    ready_wave_.shape = shape;
    ready_wave_.lanes = lanes;
    ready_wave_.can_handoff = shape == ResourceShape::MIX && lanes == LaneMask::all() && block_num == aic_count_;
    for (int32_t o = 0; o < MAX_AICPU_THREADS; o++) {
        ready_wave_.slice_first[o] = 0;
        ready_wave_.slice_count[o] = 0;
    }

    CoreTracker::BitStates local_slots = compute_local_ready_slots(owner, shape, lanes);
    int32_t my_avail = local_slots.count();
    ReadyWaveLocal &local = ready_wave_local_[owner];
    local.gen = next_attempt;
    local.gated_checked_gen = next_attempt;
    local.offered = my_avail;
    local.frozen_slots = local_slots;

    always_assert(my_avail < block_num);
    ready_wave_.remaining.store(0, std::memory_order_relaxed);
    ready_wave_.offer.store(
        static_cast<uint64_t>(my_avail + 1) << (owner * READY_WAVE_OFFER_BITS), std::memory_order_relaxed
    );
    ready_wave_.state.store(ReadyWaveState::Collecting, std::memory_order_release);
    drain_state_.sync_start_pending.store(READY_SS_GATE, std::memory_order_release);
}

int32_t SchedulerContext::publish_ready_wave_slice(
    int32_t owner, ChipTaskSlotState &slot, ResourceShape shape, int32_t first, int32_t count,
    CoreTracker::BitStates slots, [[maybe_unused]] bool wave
) {
    always_assert(count > 0);
#if SIMPLER_DFX
    const bool phases = wave && chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES;
    const uint64_t prep_t0 = phases ? get_sys_cnt_aicpu() : 0;
#endif
    PublishHandle handles[CoreTracker::MAX_CORE_PER_THREAD];
    int32_t offsets[CoreTracker::MAX_CORE_PER_THREAD];
    for (int32_t i = 0; i < count; i++) {
        always_assert(slots.has_value());
        offsets[i] = slots.pop_first();
    }
    const bool is_mix = (shape == ResourceShape::MIX);
    prefetch_block_dst(owner, offsets[0], is_mix);
    int n = 0;
    for (int32_t i = 0; i < count; i++) {
        if (i + 1 < count) prefetch_block_dst(owner, offsets[i + 1], is_mix);
        n += prepare_block_for_dispatch(owner, offsets[i], slot, shape, /*to_pending=*/false, first + i, &handles[n]);
    }
    wmb();
    uint64_t issue_ts = 0;
#if SIMPLER_DFX
    uint64_t pub_t0 = 0;
    if (phases) {
        pub_t0 = get_sys_cnt_aicpu();
        chip_swimlane_aicpu_record_sched_phase(
            owner, SchedPhaseKind::DrainPrepare, prep_t0, pub_t0, sched_chip_swimlane_[owner].sched_loop_count,
            static_cast<uint32_t>(n)
        );
    }
    if (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHEDULE_TIMING) {
        issue_ts = pub_t0 != 0 ? pub_t0 : get_sys_cnt_aicpu();
    }
#endif
    if (!publish_task_batch(handles, n, issue_ts, owner)) return 0;
#if SIMPLER_DFX
    if (phases) {
        chip_swimlane_aicpu_record_sched_phase(
            owner, SchedPhaseKind::DrainPublish, pub_t0, get_sys_cnt_aicpu(),
            sched_chip_swimlane_[owner].sched_loop_count, static_cast<uint32_t>(n)
        );
        sched_chip_swimlane_[owner].phase_dispatch_count -= n;
    }
#endif
    sched_->record_published_blocks(slot, count);
    return count;
}

// Every scheduler has published its slice and only the last publisher may consume
// the next head. Peers no longer read this descriptor while waiting for a new generation.
bool SchedulerContext::try_handoff_ready_mix(int32_t owner, uint64_t gen) {
    auto *queues = sched_->ready_sync_queues;
    auto &mix = queues[static_cast<int>(ResourceShape::MIX)];
    const uint64_t pos = mix.dequeue_pos.load(std::memory_order_relaxed);
    ChipTaskSlotState *next = mix.exclusive_mix_head(pos);
    if (next == nullptr || next->logical_block_num != aic_count_ || !(next->active_mask == LaneMask::all()) ||
        queues[static_cast<int>(ResourceShape::AIC)].size() != 0 ||
        queues[static_cast<int>(ResourceShape::AIV)].size() != 0 || sched_->dummy_ready_queue.size() != 0 ||
        sched_->early_sync_start_queue.size() != 0 || is_completed()) {
        return false;
    }

    always_assert(next->next_block_idx.load(std::memory_order_acquire) == 0);
    always_assert(next->payload->early_dispatch_state.load(std::memory_order_acquire) != EARLY_DISPATCH_STAGING);
    always_assert(!SchedulerState::owns_early_sync_drain(*next->payload));
    pop_reserved_mix(owner, next);

    // Both groups use all clusters and lanes. Only the shape and width carry over.
    // At most one handoff between passes through the dependency-only queue.
    const uint64_t next_gen = sync_start_drain_next_attempt(gen);
    ready_wave_.can_handoff = false;
    ready_wave_.deferred_mix_pop = false;
    ready_wave_.offer.store(0, std::memory_order_relaxed);
    ready_wave_.state.store(ReadyWaveState::Collecting, std::memory_order_relaxed);
    drain_state_.pending_task.store(next, std::memory_order_relaxed);
    // Keep READY_SS_GATE closed. The generation change publishes the entire new request.
    drain_state_.drain_attempt.store(next_gen, std::memory_order_release);
    return true;
}

int32_t SchedulerContext::service_ready_sync_wave(int32_t owner) {
    if (drain_state_.sync_start_pending.load(std::memory_order_acquire) != READY_SS_GATE || is_completed()) {
        return 0;
    }
    const uint64_t gen = drain_state_.drain_attempt.load(std::memory_order_acquire);
    ReadyWaveLocal &local = ready_wave_local_[owner];
    if (local.published_gen == gen) return 0;
#if SIMPLER_DFX
    const uint64_t drain_t0 = (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES) ? get_sys_cnt_aicpu() : 0;
#endif
    if (local.gen != gen) {
        local.gen = gen;
        local.offered = -1;
        local.frozen_slots = {};
    }

    ReadyWaveState st = ready_wave_.state.load(std::memory_order_acquire);
    if (st == ReadyWaveState::Collecting) {
        if (local.gated_checked_gen != gen) {
            local.gated_checked_gen = gen;
            if (has_local_gated_work(owner)) {
                uint64_t cur = ready_wave_.offer.load(std::memory_order_acquire);
                while ((cur & (READY_WAVE_OFFER_COMMITTED | READY_WAVE_OFFER_FALLBACK)) == 0) {
                    if (ready_wave_.offer.compare_exchange_weak(
                            cur, cur | READY_WAVE_OFFER_FALLBACK, std::memory_order_acq_rel, std::memory_order_acquire
                        )) {
                        if (ready_wave_.deferred_mix_pop) {
                            pop_reserved_mix(owner, drain_state_.pending_task.load(std::memory_order_acquire));
                        }
                        ready_wave_.state.store(ReadyWaveState::Fallback, std::memory_order_release);
                        drain_state_.sync_start_pending.store(ready_wave_.block_num, std::memory_order_release);
                        return 0;
                    }
                }
            }
        }

        const ResourceShape shape = ready_wave_.shape;
        const LaneMask lanes = ready_wave_.lanes;
        const int32_t target = ready_wave_.block_num;
        if (local.offered < target && (ready_wave_.offer.load(std::memory_order_acquire) &
                                       (READY_WAVE_OFFER_COMMITTED | READY_WAVE_OFFER_FALLBACK)) == 0) {
            CoreTracker::BitStates slots = compute_local_ready_slots(owner, shape, lanes);
            int32_t avail = slots.count();
            if (avail > local.offered) {
                const int32_t shift = owner * READY_WAVE_OFFER_BITS;
                uint64_t cur = ready_wave_.offer.load(std::memory_order_acquire);
                while ((cur & (READY_WAVE_OFFER_COMMITTED | READY_WAVE_OFFER_FALLBACK)) == 0) {
                    uint64_t next =
                        (cur & ~(READY_WAVE_OFFER_MASK << shift)) | (static_cast<uint64_t>(avail + 1) << shift);
                    int32_t total = 0;
                    bool all_reported = true;
                    for (int32_t o = 0; o < active_sched_threads_; o++) {
                        const int32_t encoded = (next >> (o * READY_WAVE_OFFER_BITS)) & READY_WAVE_OFFER_MASK;
                        if (encoded == 0) {
                            all_reported = false;
                            break;
                        }
                        total += encoded - 1;
                    }
                    const bool commit = all_reported && total >= target;
                    if (commit) {
                        next |= READY_WAVE_OFFER_COMMITTED;
                    }
                    if (ready_wave_.offer.compare_exchange_weak(
                            cur, next, std::memory_order_acq_rel, std::memory_order_acquire
                        )) {
                        local.offered = avail;
                        local.frozen_slots = slots;
                        if (commit) {
                            ChipTaskSlotState *slot = drain_state_.pending_task.load(std::memory_order_acquire);
                            int32_t start = 0;
                            if (ready_wave_.deferred_mix_pop) pop_reserved_mix(owner, slot);
                            int32_t got = slot->claim_block_range(target, target, start);
                            always_assert(start == 0 && got == target);
                            int32_t cursor = 0;
                            int32_t participants = 0;
                            for (int32_t o = 0; o < active_sched_threads_; o++) {
                                int32_t offered = static_cast<int32_t>(
                                                      (next >> (o * READY_WAVE_OFFER_BITS)) & READY_WAVE_OFFER_MASK
                                                  ) -
                                                  1;
                                int32_t take = std::min(offered, target - cursor);
                                ready_wave_.slice_first[o] = cursor;
                                ready_wave_.slice_count[o] = take;
                                cursor += take;
                                if (take > 0) participants++;
                            }
                            always_assert(cursor == target && participants >= 1);
                            ready_wave_.can_handoff &= participants == active_sched_threads_;
                            ready_wave_.remaining.store(active_sched_threads_, std::memory_order_relaxed);
                            ready_wave_.state.store(ReadyWaveState::Publishing, std::memory_order_release);
                            st = ReadyWaveState::Publishing;
                        }
                        break;
                    }
                }
            }
        }

        if (st == ReadyWaveState::Collecting && !core_trackers_[owner].has_any_running_cores()) {
            for (int32_t spin = 0; spin < READY_WAVE_IDLE_SPIN_LIMIT; spin++) {
                if (is_completed() ||
                    drain_state_.sync_start_pending.load(std::memory_order_acquire) != READY_SS_GATE) {
                    return 0;
                }
                st = ready_wave_.state.load(std::memory_order_acquire);
                if (st != ReadyWaveState::Collecting) break;
                SPIN_WAIT_HINT();
            }
        }
    }

    if (st != ReadyWaveState::Publishing || is_completed()) return 0;

    local.published_gen = gen;
    const int32_t count = ready_wave_.slice_count[owner];
    ChipTaskSlotState *slot = drain_state_.pending_task.load(std::memory_order_acquire);
    if (count > 0 && !publish_ready_wave_slice(
                         owner, *slot, ready_wave_.shape, ready_wave_.slice_first[owner], count, local.frozen_slots
                     )) {
        return 0;
    }

    // Owners with an empty slice also release their reference to the descriptor.
    if (ready_wave_.remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        if (!is_completed()) {
            sched_->propagate_dispatch_fanin(*slot);
        }
        if (is_completed() || !ready_wave_.can_handoff || !try_handoff_ready_mix(owner, gen)) {
            drain_state_.pending_task.store(nullptr, std::memory_order_relaxed);
            ready_wave_.state.store(ReadyWaveState::Idle, std::memory_order_relaxed);
            drain_state_.sync_start_pending.store(0, std::memory_order_release);
        }
    } else {
        while (!is_completed() && drain_state_.drain_attempt.load(std::memory_order_acquire) == gen &&
               drain_state_.sync_start_pending.load(std::memory_order_acquire) == READY_SS_GATE) {
            SPIN_WAIT_HINT();
        }
    }
#if SIMPLER_DFX
    if (drain_t0 != 0 && count > 0) {
        chip_swimlane_aicpu_record_sched_phase(
            owner, SchedPhaseKind::Drain, drain_t0, get_sys_cnt_aicpu(), sched_chip_swimlane_[owner].sched_loop_count,
            static_cast<uint32_t>(count)
        );
    }
#endif
    return count;
}

// Take ownership of slot_state and signal all threads to enter drain mode.
// Returns true if this thread won the CAS and owns the drain slot.
// Returns false if another thread already holds drain; caller must re-push slot_state.
//
// Two-phase protocol: CAS 0 -> -1 (sentinel) to claim ownership, store task and
// reset staging state, then release-store block_num. Other threads acquire-load
// sync_start_pending; seeing block_num > 0 ensures all relaxed stores are visible.
bool SchedulerContext::enter_drain_mode(ChipTaskSlotState *slot_state, int32_t block_num) {
    int32_t expected = 0;
    if (!drain_state_.sync_start_pending.compare_exchange_strong(
            expected, -1, std::memory_order_acquire, std::memory_order_relaxed
        )) {
        return false;  // Another thread already holds the drain slot.
    }
    // Advance the attempt before publishing the new task so delayed participants
    // from the previous round cannot satisfy this round's ack tree.
    uint64_t next_attempt = sync_start_drain_next_attempt(drain_state_.drain_attempt.load(std::memory_order_relaxed));
    drain_state_.drain_attempt.store(next_attempt, std::memory_order_release);
    drain_state_.pending_task.store(slot_state, std::memory_order_release);
    drain_state_.drain_stage_go.store(0, std::memory_order_relaxed);
    drain_state_.drain_stage_done_mask.store(0, std::memory_order_relaxed);
    drain_state_.drain_running_staged.store(0, std::memory_order_relaxed);
    // Release store: all stores above are now visible to any thread that
    // acquire-loads sync_start_pending and sees block_num > 0.
    drain_state_.sync_start_pending.store(block_num, std::memory_order_release);
    return true;
}

// Count total available resources across all scheduler threads for a given shape.
// include_pending adds each thread's pending-capable cores/clusters — used by the
// gated (early) sync_start drain, which pre-stages onto idle running slots AND onto
// busy cores' pending slots. The ready drain (include_pending=false) counts idle only.
int32_t SchedulerContext::count_global_available(ResourceShape shape, LaneMask lanes, bool include_pending) {
    int32_t total = 0;
    for (int32_t t = 0; t < active_sched_threads_; t++) {
        total += core_trackers_[t].count_available_blocks(shape, lanes, include_pending);
    }
    return total;
}

// Stage one thread's share of a sync_start cohort: CAS-claim block indices and
// publish them onto THIS thread's own cores. The global drain calls this
// concurrently on peers; the local fast path calls it only after proving this
// tracker can hold the entire cohort. Each thread touches only its own tracker
// and doorbell-table entries; the CAS on next_block_idx and fetch_or into
// staged_core_mask are the only cross-thread points.
//
// Gated (early) sync_start staging, whether local or through the global drain, pre-stages
// every block behind its doorbell (prepare_block_for_dispatch is force-gated for the claimed
// range) and defers launch to the rendezvous: idle cores take a gated RUNNING slot; busy
// cores take a gated PENDING slot (promoted by Case 3.3 as those cores' running tasks FIN).
// A non-gated (ready) drain leaves early_dispatch_state==NONE, so every block launches
// immediately on an idle running slot and the pending pass is skipped. For MIX, a gated
// block uses SPLIT placement (each core independently: idle->running, busy->pending) — safe
// only because gated.
SchedulerContext::SyncStartStageResult SchedulerContext::stage_sync_start_cores(
    ChipTaskSlotState *slot_state, int32_t block_num, int32_t thread_idx, bool gated,
    [[maybe_unused]] bool record_drain_phases
) {
    CoreTracker &tracker = core_trackers_[thread_idx];
    ResourceShape shape = slot_state->active_mask.to_shape();
    LaneMask lanes = slot_state->active_mask;
    bool mix_split = gated && shape == ResourceShape::MIX;
    SyncStartStageResult result;

    // Stage from this thread's `valid` cores/clusters: CAS-claim a block-index range sized to
    // what this thread can place (against peers claiming concurrently), then publish those
    // blocks onto valid cores. prepare_block_for_dispatch decides each MIX core's slot per-core
    // (idle -> running, busy -> pending when to_pending); a MIX cluster's idle cores are the
    // running-slot cores, counted BEFORE staging mutates the tracker (rendezvous seed).
    auto stage = [&](CoreTracker::BitStates valid, bool to_pending) {
        while (valid.has_value()) {
            int32_t avail = valid.count();
            int32_t start = 0;
            int32_t claim = slot_state->claim_block_range(block_num, avail, start);
            if (claim == 0) return;
#if SIMPLER_DFX
            bool sub_prof = record_drain_phases && chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES;
            uint64_t prep_t0 = sub_prof ? get_sys_cnt_aicpu() : 0;
#endif
            PublishHandle handles[CoreTracker::MAX_CLUSTERS * 3];
            int handle_count = 0;
            int32_t claimed[CoreTracker::MAX_CLUSTERS * 3];
            for (int32_t b = 0; b < claim; b++)
                claimed[b] = valid.pop_first();
            bool is_mix = (shape == ResourceShape::MIX);
            if (claim > 0) prefetch_block_dst(thread_idx, claimed[0], is_mix);
            for (int32_t b = 0; b < claim; b++) {
                if (b + 1 < claim) prefetch_block_dst(thread_idx, claimed[b + 1], is_mix);
                auto core_offset = claimed[b];
                if (shape == ResourceShape::MIX) {
                    result.running_cores += tracker.mix_cluster_idle_core_count(core_offset, lanes);
                }
                handle_count += prepare_block_for_dispatch(
                    thread_idx, core_offset, *slot_state, shape, to_pending, start + b, &handles[handle_count], gated
                );
            }
            wmb();
            uint64_t dispatch_ts = 0;
#if SIMPLER_DFX
            uint64_t pub_t0 = 0;
            if (sub_prof) {
                pub_t0 = get_sys_cnt_aicpu();
                // DrainPrepare bar: cluster scan happened before this lambda, so this covers the
                // build_payload work for `claim` blocks (handle_count subtasks).
                chip_swimlane_aicpu_record_sched_phase(
                    thread_idx, SchedPhaseKind::DrainPrepare, prep_t0, pub_t0,
                    sched_chip_swimlane_[thread_idx].sched_loop_count, static_cast<uint32_t>(handle_count)
                );
            }
            if (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHEDULE_TIMING) {
                dispatch_ts = pub_t0 != 0 ? pub_t0 : get_sys_cnt_aicpu();
            }
#endif
            // Accumulate this batch's gated cores into a LOCAL mask and OR it into the shared
            // staged_core_mask ONCE below, instead of a seq_cst fetch_or per subtask — that
            // per-write atomic contends across all drain threads on the same 2 words and was
            // ~half the publish cost. The doorbell-table writes stay per-core (unique cid, no
            // contention).
            uint64_t my_mask[EARLY_DISPATCH_CORE_MASK_WORDS] = {0};
            if (!publish_task_batch(
                    handles, handle_count, dispatch_ts, thread_idx, gated ? my_mask : nullptr,
                    shape == ResourceShape::MIX || !to_pending
                )) {
                result.retired = true;
                return;
            }
            result.staged_blocks += claim;
            if (gated) {
                for (int w = 0; w < EARLY_DISPATCH_CORE_MASK_WORDS; w++) {
                    if (my_mask[w] != 0) {
                        slot_state->payload->staged_core_mask[w].fetch_or(my_mask[w], std::memory_order_seq_cst);
                    }
                }
            }
#if SIMPLER_DFX
            if (sub_prof) {
                // DrainPublish bar: the MMIO write_reg per subtask (+ gated doorbell/mask record).
                chip_swimlane_aicpu_record_sched_phase(
                    thread_idx, SchedPhaseKind::DrainPublish, pub_t0, get_sys_cnt_aicpu(),
                    sched_chip_swimlane_[thread_idx].sched_loop_count, static_cast<uint32_t>(handle_count)
                );
            }
#endif
            sched_->record_published_blocks(*slot_state, claim);
            // AIC/AIV running placement (whole block on idle cores); MIX running cores are
            // counted per-cluster above (mix_cluster_idle_core_count).
            if (gated && shape != ResourceShape::MIX && !to_pending) result.running_cores += handle_count;
        }
    };

    if (mix_split) {
        // Gated MIX: to_pending=true opts every BUSY used core into its pending slot while idle
        // used cores take running slots (prepare_block_for_dispatch: to_pending && !is_core_idle).
        stage(tracker.get_mix_split_cluster_offset_states(lanes), /*to_pending=*/true);
    } else {
        auto idle = (shape == ResourceShape::MIX) ? tracker.get_mix_running_cluster_offset_states(lanes) :
                                                    tracker.get_idle_core_offset_states(shape);
        stage(idle, /*to_pending=*/false);  // idle -> running (ready launch + gated pre-stage)
        if (gated && !result.retired) {
            stage(tracker.get_pending_core_offset_states(shape), /*to_pending=*/true);
        }
    }
    return result;
}

// A positive block count selects the capacity drain. READY_SS_GATE uses the owner offer protocol.
//
// Protocol:
//   1. Ack barrier: all threads signal they've stopped dispatch through an O(log N)
//      tree. Thread 0 publishes the completed root token before followers continue.
//      Each ack carries the current attempt, so an attempt change invalidates the old cohort.
//   2. Availability: thread 0 checks global resources. If insufficient it advances the
//      attempt so all threads resume completion polling and retry. If sufficient it
//      releases parallel staging (stage_go).
//   3. Parallel stage: EVERY thread stages its OWN cores concurrently (CAS-claimed block
//      indices), accumulates its running-slot cores, and marks its stage_done bit.
//   4. Finalize: the coordinator waits for all stage_done bits, seeds the rendezvous
//      (running_slot_count) for a gated drain, and reopens the gate
//      (a release-store the followers acquire, so the seed is visible before any
//      completion promotes a pending block). Followers spin until the gate reopens.
int32_t SchedulerContext::handle_drain_mode(int32_t thread_idx, [[maybe_unused]] uint64_t *out_stage_wall_cycles) {
#if SIMPLER_DFX
    bool drain_prof = (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES && out_stage_wall_cycles != nullptr);
    uint64_t drain_acked_ts = 0;  // set immediately before staging; used to measure the stage wall
#endif
    // Every spin in this function honors is_completed(): once the run latches
    // completed_ (all tasks done, or a fatal error raised elsewhere), peers leave
    // the dispatch loop and stop participating in the drain. A thread parked in a
    // drain spin would then wait forever for acks / a gate-open that can no longer
    // arrive -- the AICPU watchdog never fires here because these spins live
    // outside the dispatch loop's wall-clock budget, so the hang escalates straight
    // to the 3 s STARS op-exec timeout (507018) and poisons the device. Bailing on
    // completed_ is always safe: any pending sync_start task is either already
    // dispatched (a stale re-popped slot) or moot under teardown, and deinit()
    // resets drain_state_ before the next run, so leaving it dirty is harmless.
    // Spin until drain is fully initialized (sentinel -1 -> block_num > 0).
    int32_t block_num;
    do {
        if (is_completed()) return 0;
        block_num = drain_state_.sync_start_pending.load(std::memory_order_acquire);
    } while (block_num < 0);
    if (block_num == 0 || block_num == READY_SS_GATE) return 0;

    uint32_t all_acked = (1u << active_sched_threads_) - 1;
    uint64_t drain_attempt = drain_state_.drain_attempt.load(std::memory_order_acquire);
    uint64_t subtree_token = sync_start_drain_ack_subtree_token(drain_attempt);

    // Production uses one store per thread: an O(log N) reduction with O(1)
    // fan-out per thread and no shared RMW.
    for (int32_t child : {thread_idx * 2 + 1, thread_idx * 2 + 2}) {
        if (child >= active_sched_threads_) continue;
        while (drain_ack_tokens_[child].load(std::memory_order_acquire) != subtree_token) {
            if (is_completed()) return 0;
            if (drain_state_.drain_attempt.load(std::memory_order_acquire) != drain_attempt) return 0;
            SPIN_WAIT_HINT();
        }
    }
    drain_ack_tokens_[thread_idx].store(subtree_token, std::memory_order_release);
    if (thread_idx != 0) {
        while (drain_ack_tokens_[0].load(std::memory_order_acquire) != subtree_token) {
            if (is_completed()) return 0;
            if (drain_state_.drain_attempt.load(std::memory_order_acquire) != drain_attempt) return 0;
            SPIN_WAIT_HINT();
        }
    }

    bool coordinator = thread_idx == 0;

    ChipTaskSlotState *slot_state = drain_state_.pending_task.load(std::memory_order_acquire);
    // OWNER is acquired before the drain is published and persists through
    // completion, so every staging thread makes the same gate decision even if
    // producer release changes early_dispatch_state during the barrier.
    bool gated = slot_state->payload != nullptr && SchedulerState::owns_early_sync_drain(*slot_state->payload);

    if (coordinator) {
        ResourceShape shape = slot_state->active_mask.to_shape();
        // A gated drain may pre-stage onto pending slots too (idle+pending); the ready drain
        // needs block_num idle cores/clusters.
        int32_t available = count_global_available(shape, slot_state->active_mask, /*include_pending=*/gated);
        if (available < block_num) {
            // Insufficient -- reset so all threads resume completion polling to free cores, then retry.
            drain_state_.drain_attempt.store(sync_start_drain_next_attempt(drain_attempt), std::memory_order_release);
            return 0;
        }
        // Release parallel staging: every thread (this one included) now stages its own cores.
        drain_state_.drain_running_staged.store(0, std::memory_order_relaxed);
        drain_state_.drain_stage_done_mask.store(0, std::memory_order_relaxed);
        drain_state_.drain_stage_go.store(1, std::memory_order_release);
    } else {
        // Followers wait for the go signal, or bail if the coordinator
        // advanced the attempt after finding insufficient resources.
        while (drain_state_.drain_stage_go.load(std::memory_order_acquire) == 0) {
            if (is_completed()) return 0;
            if (drain_state_.drain_attempt.load(std::memory_order_acquire) != drain_attempt) return 0;
            SPIN_WAIT_HINT();
        }
    }

    // Parallel stage this thread's own cores (CAS-claimed block indices), then mark done.
#if SIMPLER_DFX
    if (drain_prof) drain_acked_ts = get_sys_cnt_aicpu();  // pre-stage
#endif
    SyncStartStageResult staged =
        stage_sync_start_cores(slot_state, block_num, thread_idx, gated, /*record_drain_phases=*/true);
    if (staged.retired) return 0;  // The other drain participants observe completed_.
#if SIMPLER_DFX
    // out param carries the PURE stage_sync_start_cores wall (build_payload + MMIO publish of
    // this thread's cores), isolating it from availability + stage_go handshake.
    if (drain_prof && drain_acked_ts != 0) *out_stage_wall_cycles = get_sys_cnt_aicpu() - drain_acked_ts;
#endif
    drain_state_.drain_running_staged.fetch_add(staged.running_cores, std::memory_order_acq_rel);
    drain_state_.drain_stage_done_mask.fetch_or(1u << thread_idx, std::memory_order_release);

    if (!coordinator) {
        // Follower staging is done; wait for the coordinator to reopen the gate.
        // sync_start_pending==0 synchronizes with finalize, so the running_slot_count seed is
        // visible before this thread resumes completions.
        while (drain_state_.sync_start_pending.load(std::memory_order_acquire) != 0) {
            if (is_completed()) return staged.staged_blocks;
            if (drain_state_.drain_attempt.load(std::memory_order_acquire) != drain_attempt)
                return staged.staged_blocks;
            SPIN_WAIT_HINT();
        }
        return staged.staged_blocks;
    }

    // Coordinator: wait for all threads to finish staging, then seed the rendezvous and reopen.
    while ((drain_state_.drain_stage_done_mask.load(std::memory_order_acquire) & all_acked) != all_acked) {
        if (is_completed()) return staged.staged_blocks;
        SPIN_WAIT_HINT();
    }
    if (gated) {
        // Seed the rendezvous with the running-slot cores staged across all threads; pending
        // cores advance it as they promote. try_launch_sync_start_cohort (producer release) rings iff
        // this already equals popcount(staged_core_mask) — i.e. no pending spill.
        slot_state->payload->running_slot_count.store(
            static_cast<int16_t>(drain_state_.drain_running_staged.load(std::memory_order_acquire)),
            std::memory_order_seq_cst
        );
    }
    // Clear drain state and reopen the gate FIRST, so the other threads resume immediately.
    // Release fence sequences the seed + tracker mutations before sync_start_pending. The
    // attempt remains published while the gate is open; the next drain owner advances it
    // behind the -1 sentinel. Followers identify reopen by gate-open or attempt change.
    // `slot_state` is a local holding the fa_fused slot (not drain_state_), so it stays valid for
    // the propagate below even if a new drain reuses pending_task after reopen.
    std::atomic_thread_fence(std::memory_order_release);
    drain_state_.pending_task.store(nullptr, std::memory_order_release);
    drain_state_.drain_stage_go.store(0, std::memory_order_relaxed);
    drain_state_.drain_stage_done_mask.store(0, std::memory_order_relaxed);
    drain_state_.sync_start_pending.store(0, std::memory_order_release);

    // Recheck after publishing the drain seed. The producer-side rendezvous check can race
    // ahead of drain completion and fail while running_slot_count is still incomplete. When
    // every block landed directly in a running slot, no pending promotion remains to retry it.
    if (gated) {
        sched_->retry_sync_start_rendezvous_after_staging(*slot_state);
    } else {
        sched_->propagate_dispatch_fanin(*slot_state);
    }
    SchedulerState::finish_early_sync_drain(*slot_state->payload);
    return staged.staged_blocks;
}
