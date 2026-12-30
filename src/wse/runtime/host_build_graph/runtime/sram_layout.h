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
#include "sram_access.h"
#include "global_context.h"
#include "../common/kernel_mode.h"
#include "scheduler/scheduler_graph.h"

namespace wse {
struct ManagedDma;
// Immutable calendar operands. Only the pointed-to words carry inter-Core state.
struct SyncCondition {
    uint32_t *address;
    uint32_t target, increments;
};
struct TaskRecord;
// The receiving Core owns the ready threshold. A managed send arms its
// absolute target at row retirement. For a Tensor, target is the fixed
// number of bytes per round and ready is the last published threshold.
struct NotifySlot {
    uint32_t ready, target;
    const TaskRecord *sender;
};
struct TaskRecord {
    uint64_t ref, entry;
    SyncCondition completion;
    SyncCondition *predecessors;
    TaskRecord *next_control;
    uint32_t blocks, has_predicate, predecessor_count, last_tick;
    SchedulerDispatchPredicate predicate;
    WseKernelMode mode;
};
// Only one row retires a local Task. Distributed leaves need exact
// per-Block accounting only when the simulator is capturing events.
enum class Retirement : uint8_t { NONE, COMPLETE, TRACE, DEFER };
struct Work {
    TaskRecord *task;
    uint32_t block, thread_num;
    uint16_t group_count;
    bool reclaim_output : 1;
    Retirement retirement : 2;
    // A rank is a local lane index. Pack the four ranks to retain the 72-byte calendar row.
    static constexpr uint8_t INACTIVE_PE = UINT8_MAX;
    uint8_t pe_rank[PE_PER_CORE];
    const SyncCondition *conditions;
    uint32_t wait_count;
    uint32_t tick, output_mask;
    bool started, execute, has_notify;
    uint32_t tensor_count, scalar_count;
    uint64_t tensors_offset;
    // Kernel scalars followed by an optional counter table, or a WseCommPlan.
    uint64_t parameters_offset;
};
static_assert(sizeof(Work) == 72 && std::is_standard_layout_v<Work> && std::is_trivially_copyable_v<Work>);
struct CoreControl {
    uint32_t initialized, ready, quiet, retired;
    uint64_t base;
    Work *blocks;
    uint32_t head, size;
    SramAccess access;
    GlobalContext global;
    TaskRecord *first_control;
    NotifySlot *subscriptions;
    uint64_t counter_base;
    uint32_t counter_count, pending_arrivals;
    ManagedDma *managed_dma;
};
static_assert(std::is_standard_layout_v<TaskRecord> && std::is_trivially_copyable_v<TaskRecord>);
static_assert(sizeof(NotifySlot) == 16 && std::is_trivially_copyable_v<NotifySlot>);
static_assert(std::is_standard_layout_v<CoreControl> && std::is_trivially_copyable_v<CoreControl>);
}  // namespace wse
