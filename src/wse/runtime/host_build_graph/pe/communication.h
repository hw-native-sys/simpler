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
#include "launch.h"
#include "sram_access.h"
#include "wse/write_notify.h"
#include <atomic>
#include <cstring>
#include <stdexcept>

namespace wse {
inline bool has_calendar_row(const WseNodePlan &plan) { return plan.entry || plan.comm_index; }

struct TaskRecord;

// A collective output is issued after every contributing Move. Only
// remote payload bytes count towards the receiving Core's DMA threshold.
struct CollectiveOutput {
    uint32_t *remaining_outputs;  // Shared by the Task, serialized by the Run lock.
    uint32_t index, pending_moves, counter_id, bytes, local_ready;

    bool finish_move() { return __atomic_sub_fetch(&pending_moves, 1u, __ATOMIC_ACQ_REL) == 0; }
};

struct Communication {
    WseCommPlan plan;
    const TaskRecord *task;
    CollectiveOutput *output;  // Null for a single transfer.
};
static_assert(std::is_trivially_copyable_v<Communication> && std::is_standard_layout_v<Communication>);
static_assert(std::is_trivially_copyable_v<CollectiveOutput> && std::is_standard_layout_v<CollectiveOutput>);

inline void validate_comm_row(
    const WseCommPlan &plan, uint32_t core, const SramRegion *storage, uint32_t cores, const Tensor *tensors
) {
    const auto &t = plan.transfer;
    if (plan.dst_core >= cores || !t.rows || !t.row_bytes || (t.rows > 1 && t.dst_stride_bytes < t.row_bytes))
        throw std::invalid_argument("invalid WSE communication destination or layout");

    auto check = [&](uint32_t owner, uint64_t start, uint64_t bytes) {
        const auto &region = storage[owner];
        if (start < region.base || start >= region.runtime_base || bytes > region.runtime_base - start)
            throw std::invalid_argument("WSE communication operand outside its Core's application SRAM");
    };
    auto span = [&](uint32_t owner, const Tensor &tensor, uint64_t start, uint64_t stride) {
        uint64_t base, bytes;
        if (!tensor_span(tensor, base, bytes) || start != base || t.row_bytes > bytes ||
            (t.rows > 1 && stride > (bytes - t.row_bytes) / (t.rows - 1)))
            throw std::invalid_argument("WSE communication exceeds its Tensor view");
        check(owner, start, (t.rows - 1) * stride + t.row_bytes);
    };
    span(core, tensors[0], t.src, t.src_stride_bytes);
    span(plan.dst_core, tensors[1], t.dst, t.dst_stride_bytes);
    if (plan.kind == WseCommKind::WRITE_WITH_NOTIFY) {
        if (plan.dst_core == core) throw std::invalid_argument("WSE WriteWithNotify requires distinct Cores");
        check(plan.dst_core, t.notify_address, sizeof(uint32_t));
        write_notify_bytes(t);
        return;
    }
    if (core != plan.dst_core || t.notify_address)
        throw std::invalid_argument("WSE local communication requires a single Core and no counter");
    if (plan.kind == WseCommKind::ALIAS) {
        if (t.dst != t.src || (t.rows > 1 && t.src_stride_bytes != t.dst_stride_bytes))
            throw std::invalid_argument("WSE alias requires identical source and destination");
    } else if (plan.kind != WseCommKind::LOCAL_COPY || (t.rows > 1 && t.src_stride_bytes < t.row_bytes) ||
               local_copy_overlaps(t.src, t.dst, t)) {
        throw std::invalid_argument("WSE local copy requires disjoint source and destination");
    }
}

// Each PE owns exactly DmaSlotsPerPe tickets. A compute kernel which does not
// submit its own DMA can run with all managed tickets outstanding.
struct ManagedDma {
    struct Ticket {
        DmaEvent event;
        uint32_t task, segment, reclaim_before;
        WseMoveRef transfer;
    };
    DmaPort raw;
    Ticket tickets[PE_PER_CORE][DmaSlotsPerPe];
    uint32_t core;
    WseRun *run;
    void issue(uint32_t pe, uint32_t task, const WseCommPlan &plan, WseMoveRef ref);
    void reclaim_output(uint32_t writer);
    void drain(uint32_t pe, uint32_t task = UINT32_MAX);
    bool reap(uint32_t pe, uint32_t task = UINT32_MAX);
    bool has_kernel_tickets(uint32_t pe);
    DmaPort kernel_port();
};
static_assert(std::is_trivially_copyable_v<ManagedDma> && std::is_standard_layout_v<ManagedDma>);
}  // namespace wse
