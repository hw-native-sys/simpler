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
#include "device/graph_image_source.h"
#include "runtime.h"
#include "aicpu/chip_swimlane_collector_aicpu.h"

int32_t GraphMaterializer::run(SchedulerContext &scheduler, Runtime *runtime, int32_t thread_idx) {
    always_assert(scheduler.sched_ != nullptr);
    SharedMemoryHeader *header = scheduler.sched_->sm_header;
    if (header == nullptr) return -1;
    const GraphImageView image = graph_image_view_for_reader(*runtime);
    int32_t prepared_total = 0;
    int32_t result_code = 0;
#if SIMPLER_DFX
    auto &chip_swimlane = scheduler.sched_chip_swimlane_[thread_idx];
    chip_swimlane.reset();
    chip_swimlane.chip_swimlane_enabled = scheduler.chip_swimlane_level_ != ChipSwimlaneLevel::DISABLED;
#endif
    // All tagged entries are localized and queued before runtime_init_ready_.
    // M alone owns each popped Graph until its final publication returns.
    while (scheduler.check_latched_sched_error(thread_idx, header, runtime) != LoopAction::BREAK_LOOP) {
        TaskId identity = TaskId::invalid();
        ChipTaskSlotState *slot = scheduler.sched_->graph_prepare_queue.pop_tagged(&identity);
        if (slot == nullptr) break;
        if (slot->task_kind != TaskKind::GRAPH || slot->to_descriptor().task_id != identity) {
            scheduler.fail_scheduler(runtime, thread_idx, SIMPLER_ERROR_INVALID_ARGS);
            result_code = -1;
            break;
        }
        while (scheduler.check_latched_sched_error(thread_idx, header, runtime) != LoopAction::BREAK_LOOP) {
#if SIMPLER_DFX
            uint64_t start =
                scheduler.chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES ? get_sys_cnt_aicpu() : 0;
            ++chip_swimlane.sched_loop_count;
#endif
            int32_t made = 0;
            const GraphMaterializeResult state =
                scheduler.sched_->prepare_graph_task(*slot, image, thread_idx, GRAPH_MATERIALIZE_SLICE_TASKS, &made);
            if (scheduler.check_latched_sched_error(thread_idx, header, runtime) == LoopAction::BREAK_LOOP) break;
            if ((state != GraphMaterializeResult::PENDING && state != GraphMaterializeResult::MATERIALIZED) ||
                (state == GraphMaterializeResult::PENDING && made <= 0)) {
                scheduler.fail_scheduler(runtime, thread_idx, SIMPLER_ERROR_INVALID_ARGS);
                result_code = -1;
                break;
            }
            if (made > 0) {
                prepared_total += made;
                progress_.fetch_add(static_cast<uint64_t>(made), std::memory_order_release);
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
    done_.store(true, std::memory_order_release);
    scheduler.flush_thread_diagnostics(thread_idx);
    return result_code < 0 ? result_code : prepared_total;
}
