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
#include "scheduler/scheduler_graph.h"

namespace wse {
struct CommArrival;
struct ManagedDma;
// Immutable calendar operands. Only the pointed-to words carry inter-PE state.
struct SyncCondition {
    uint32_t *address;
    uint32_t target, increments;
};
struct TaskRecord {
    uint64_t ref, entry;
    SyncCondition completion;
    SyncCondition *predecessors;
    TaskRecord *next_control;
    uint32_t blocks, has_predicate, predecessor_count;
    SchedulerDispatchPredicate predicate;
};
struct Work {
    TaskRecord *task;
    uint32_t block, thread_num;
    uint32_t group_count, pe_rank[PE_PER_CORE];
    SyncCondition block_join;
    bool started, execute, joined;
    // Kernel and communication rows are mutually exclusive. Communication
    // operands are compact transfers, never retained kernel Tensor arguments.
    union {
        uint32_t tensor_count;
        uint32_t move_count;
    };
    uint32_t scalar_count;
    union {
        uint64_t tensors_offset;
        uint64_t strides_offset;
    };
    // Kernel scalars or an array of Communication records.
    uint64_t parameters_offset;
};
static_assert(sizeof(Work) == 88 && std::is_standard_layout_v<Work> && std::is_trivially_copyable_v<Work>);
struct PeCalendar {
    uint32_t *rows;
    uint32_t head, size;
    bool arrived;
};
struct CoreControl {
    uint32_t initialized, ready, quiet, retired;
    uint64_t base;
    Work *blocks;
    PeCalendar calendars[PE_PER_CORE];
    SramAccess access;
    GlobalContext global;
    TaskRecord *first_control;
    CommArrival *arrivals;
    ManagedDma *managed_dma;
};
static_assert(std::is_standard_layout_v<TaskRecord> && std::is_trivially_copyable_v<TaskRecord>);
static_assert(std::is_standard_layout_v<CoreControl> && std::is_trivially_copyable_v<CoreControl>);
}  // namespace wse
