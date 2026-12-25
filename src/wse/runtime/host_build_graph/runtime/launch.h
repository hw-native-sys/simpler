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
#include "wse/barrier_trace.h"
#include "wse/sa_types.h"

#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include "calendar_sync.h"
#include "../common/kernel_mode.h"
#include "wse/dma_types.h"
#include "wse/urma_types.h"
#include "common/hardware_spec.h"
#include "scheduler/scheduler_graph.h"

inline constexpr uint32_t WSE_PE_PER_CORE = wse::PE_PER_CORE;

// Immutable host-published image. Mutable scheduling state belongs to the Core executor.
struct WseBlockPlan {
    uint32_t core_id, thread_num;
    uint32_t thread_pes[WSE_PE_PER_CORE];
    uint32_t tensor_count, scalar_count;
    uint16_t group_count;
    uint16_t guard_dma;  // Old slot user, even when its release signal is redundant.
    uint32_t output_mask;
    uint64_t tensors_offset, scalars_offset;
};

static_assert(std::is_trivially_copyable_v<WseBlockPlan> && std::is_standard_layout_v<WseBlockPlan>);

enum class WseCommKind : uint32_t { NONE, ALIAS, LOCAL_COPY, WRITE_WITH_NOTIFY };

struct WseCommPlan {
    WseCommKind kind;
    uint32_t dst_core;
    wse::DmaTransfer transfer;
    uint32_t target, generation, previous;
    uint32_t counter_id{UINT32_MAX};
    uint32_t reclaim_before{UINT32_MAX};  // Next local writer of a circular output slot.

    WseCounterRef counter() const { return {dst_core, counter_id}; }
};
static_assert(std::is_trivially_copyable_v<WseCommPlan> && std::is_standard_layout_v<WseCommPlan>);

struct WseNodePlan {
    uint64_t entry;
    uint32_t blocks;
    uint16_t host_done, has_predicate;
    WseKernelMode mode{WseKernelMode::MULTI_THREAD};
    uint32_t block_plan_count;
    uint64_t block_plans_offset;
    // Descriptor-relative array of producer node IDs. A producer completes after all its Blocks.
    uint32_t wait_count;
    uint32_t sync_start;
    uint64_t waits_offset;
    // Indices into the submission's declarations, captured when this task was submitted.
    uint32_t group_count;
    uint32_t comm_index;  // One-based index, zero for compute and control nodes.
    uint64_t groups_offset;
};
static_assert(sizeof(WseNodePlan) == 64);
static_assert(std::is_trivially_copyable_v<WseNodePlan> && std::is_standard_layout_v<WseNodePlan>);

namespace wse {
inline bool valid_block_placement(const WseBlockPlan &block, WseKernelMode mode) {
    if (block.guard_dma > 1) return false;
    if (mode == WseKernelMode::SINGLE_THREAD) {
        if (block.thread_num || block.group_count) return false;
        for (uint32_t pe : block.thread_pes)
            if (pe != 0) return false;
        return true;
    }
    if (mode != WseKernelMode::MULTI_THREAD || !block.thread_num || block.thread_num > WSE_PE_PER_CORE) return false;
    uint32_t occupied = 0;
    for (uint32_t thread = 0; thread < block.thread_num; ++thread) {
        const uint32_t pe = block.thread_pes[thread];
        if (pe >= WSE_PE_PER_CORE || (occupied & (1u << pe))) return false;
        occupied |= 1u << pe;
    }
    return true;
}

// One row schedules one Block on its assigned Core.
struct CalendarRow {
    uint32_t task, block;
    // Unit-cost earliest start. This is an ordering witness, independent of wall time.
    uint32_t tick;
};
}  // namespace wse

struct WseGroupPlan {
    uint32_t id, member_count;
    uint64_t members_offset;
    uint32_t resource;
};
static_assert(std::is_trivially_copyable_v<WseGroupPlan> && std::is_standard_layout_v<WseGroupPlan>);

struct WsePoolPlan {
    uint32_t core;
    uint64_t base, bytes;
    uint32_t counter_count, counter_capacity;
};
static_assert(std::is_trivially_copyable_v<WsePoolPlan> && std::is_standard_layout_v<WsePoolPlan>);

struct WseStoragePlan {
    uint32_t id, core;
    uint64_t address, bytes, offset, reserved, peak;
    uint32_t first_task, last_task;
    int32_t version;
    uint32_t landing;
    uint32_t ring_slot{UINT32_MAX};
};
static_assert(std::is_trivially_copyable_v<WseStoragePlan> && std::is_standard_layout_v<WseStoragePlan>);

// Task/Block/slot identifies one output. Outputs with the same consumers
// can share the arrival of their leader at the combined byte target.
struct WseTensorNotify {
    uint32_t producer, block, slot;
    WseCounterRef counter;
    uint32_t bytes;
    uint32_t leader{}, target{};
};
static_assert(std::is_trivially_copyable_v<WseTensorNotify> && std::is_standard_layout_v<WseTensorNotify>);

// A consumer has either shared waits or a list ordered by Block, never both.
struct WseTensorWait {
    static constexpr uint32_t ALL_BLOCKS = UINT32_MAX;
    uint32_t consumer, block, notify_index;
    uint32_t count{1};  // Consecutive producer IDs in the original input order.
    bool within(uint64_t limit) const { return count && uint64_t{notify_index} + count <= limit; }

    // Admission and diagnostics expand the same ordered ranges.
    template <typename Visit>
    static void for_row(const WseTensorWait *waits, uint64_t size, const wse::CalendarRow &row, Visit visit) {
        if (!size) return;
        const auto *end = waits + size;
        auto *it = std::lower_bound(waits, end, row, [](const auto &wait, const auto &key) {
            return wait.consumer != key.task ? wait.consumer < key.task : wait.block < key.block;
        });
        for (; it != end && it->consumer == row.task && (it->block == row.block || it->block == ALL_BLOCKS); ++it)
            for (uint32_t j = 0; j < it->count; ++j)
                visit(it->notify_index + j);
    }
};
static_assert(std::is_trivially_copyable_v<WseTensorWait> && std::is_standard_layout_v<WseTensorWait>);

// Each storage handoff lists unique retiring Blocks followed by the writers
// that must wait before overwriting the same physical slot.
struct WseReleaseUse {
    uint32_t storage_id, task, block;
    uint32_t wait;
};
static_assert(std::is_trivially_copyable_v<WseReleaseUse> && std::is_standard_layout_v<WseReleaseUse>);

// Contributors are ordered, unique (Task, Block) pairs. Substituting a
// completion word for a subset could block a sibling on its own successor.
inline bool wse_release_covers_task(const WseReleaseUse *contributors, uint64_t count, const WseNodePlan &source) {
    return count && source.entry && count == source.blocks && contributors[0].task == contributors[count - 1].task;
}

struct WseGraphDescriptor {
    SchedulerGraphView graph;
    uint64_t storage_offset, storage_count, pool_offset, pool_count;
    uint64_t comm_offset, comm_count;
    uint64_t notify_offset, notify_count, tensor_waits_offset, tensor_wait_count;
    uint64_t releases_offset, release_count;
    uint64_t collective_peers_offset, collective_peer_count;
    uint64_t nodes_address;
    uint64_t expected_tasks;
    uint64_t descriptor_bytes;
    uint32_t calendar_core_count, calendar_row_count;
    // Descriptor-relative offsets to Core row boundaries and packed rows.
    uint64_t calendar_indices_offset, calendar_rows_offset;
    uint32_t group_count;
    uint64_t groups_offset;

    // A later row on this Core observes the whole producer's retirement.
    // A remote push can outlive its row and must retain its arrival wait.
    uint32_t serial_source_core(const WseNodePlan &node) const {
        if (!node.block_plan_count || communication(node).kind == WseCommKind::WRITE_WITH_NOTIFY) return UINT32_MAX;
        const auto *base = reinterpret_cast<const std::byte *>(this);
        const auto *blocks = reinterpret_cast<const WseBlockPlan *>(base + node.block_plans_offset);
        const auto core = blocks->core_id;
        for (uint32_t i = 1; i < node.block_plan_count; ++i)
            if (blocks[i].core_id != core) return UINT32_MAX;
        return core;
    }

    // Admission checks table bounds and the dense indices before this lookup.
    const WseCommPlan &communication(const WseNodePlan &node) const {
        static constexpr WseCommPlan none{};
        if (!node.comm_index) return none;
        const auto *start = reinterpret_cast<const std::byte *>(this) + comm_offset;
        return reinterpret_cast<const WseCommPlan *>(start)[node.comm_index - 1];
    }
};
static_assert(std::is_trivially_copyable_v<WseGraphDescriptor> && std::is_standard_layout_v<WseGraphDescriptor>);

namespace wse {
// A reserved empty table may have a nonzero offset, which still must be valid.
inline const std::byte *descriptor_region(
    const WseGraphDescriptor &descriptor, uint64_t offset, uint64_t count, uint64_t stride, uint64_t alignment
) {
    if (count == 0 && offset == 0) return nullptr;
    if (!stride || !alignment || offset < sizeof(WseGraphDescriptor) || offset > descriptor.descriptor_bytes ||
        offset % alignment || count > (descriptor.descriptor_bytes - offset) / stride)
        throw std::invalid_argument("invalid WSE descriptor table");
    return reinterpret_cast<const std::byte *>(&descriptor) + offset;
}

template <class T>
const T *descriptor_table(const WseGraphDescriptor &descriptor, uint64_t offset, uint64_t count) {
    return reinterpret_cast<const T *>(descriptor_region(descriptor, offset, count, sizeof(T), alignof(T)));
}
}  // namespace wse

enum class WseEventKind : uint32_t {
    CONFIG_READY,
    CORE_INIT,
    PE_READY,
    GO,
    BLOCK_BEGIN,
    BLOCK_END,
    TASK_DONE,
    QUIESCENT,
    CORE_RETIRED,
    RUN_DONE,
    STOP,
    BLOCK_SKIPPED,
    THREAD_BEGIN = 16,  // Numeric IDs are persisted in wse_events.jsonl.
    THREAD_END,
    INPUTS_READY,
    GROUP_START_READY,
    ROW_BEGIN,
    READY,
    READ_ROW,
    CHECK_PREDECESSORS,
    WAIT_PREDECESSORS,
    WAIT_GROUP_START,
    PREPARE_ARGUMENTS,
    RETIRE_ROW,
    ROW_RETIRED,
    COMM_SUBMITTED,
    COMM_ARRIVED,
    COMM_RELEASED,
    CORE_READY,
    CORE_KERNEL_BEGIN,
    CORE_KERNEL_END,
    DISPATCH,
    WORKER_RETURN,
    CORE_WAIT,
    CORE_WALL,
    CORE_STARTUP
};
struct WseEvent {
    uint64_t sequence;
    uint64_t task;
    uint64_t value;  // Duration in ns for scheduler phases, event-specific payload otherwise.
    uint32_t core;
    uint32_t pe;
    uint32_t block;
    WseEventKind kind;
    uint64_t monotonic_ns;
    WseKernelMode mode{WseKernelMode::MULTI_THREAD};
    uint32_t tick{}, participants{}, rank{UINT32_MAX};
    uint64_t generation{};
    bool receiver{};
};

enum class WseSectionKind : uint32_t {
    LOCAL_TASK = 2,
    REGION_MAP = 4,
    TENSORS = 5,
    SCALARS = 6,
    DEPENDENCIES = 7,
    CORE_CONTROL = 8,
    BLOCK_QUEUE = 9,
    ALLOCATIONS = 10,
    DMA_DESCRIPTORS = 13,
    COMMUNICATION,
};
inline const char *wse_section_name(WseSectionKind kind) {
    switch (kind) {
    case WseSectionKind::LOCAL_TASK:
        return "local_task";
    case WseSectionKind::REGION_MAP:
        return "region_map";
    case WseSectionKind::TENSORS:
        return "tensors";
    case WseSectionKind::SCALARS:
        return "scalars";
    case WseSectionKind::DEPENDENCIES:
        return "dependencies";
    case WseSectionKind::CORE_CONTROL:
        return "core_control";
    case WseSectionKind::BLOCK_QUEUE:
        return "block_queue";
    case WseSectionKind::ALLOCATIONS:
        return "allocations";
    case WseSectionKind::DMA_DESCRIPTORS:
        return "dma_descriptors";
    case WseSectionKind::COMMUNICATION:
        return "communication";
    }
    return "unknown";
}
struct WseMemorySection {
    uint64_t address;
    uint64_t bytes;
    uint32_t owner;
    WseSectionKind kind;
};

struct WseRun;
// The destination callback can advance without a PE running on its Core.
inline constexpr uint32_t WSE_RECEIVER_STREAM = UINT32_MAX - 1;
extern "C" {
WseRun *wse_create_run_with_gm_windows(
    const WseGraphDescriptor *, uint32_t cores, const wse::SramRegion *, size_t region_count,
    uint32_t devices_per_gm_domain, const wse::SramAllocation *, uint32_t allocation_count,
    const WseCalendarBinding *sync, uint32_t swimlane_level, char *error, size_t error_size,
    const wse::DmaPort *dma_ports = nullptr, const wse::GlobalMemoryWindow *global_windows = nullptr,
    size_t global_window_count = 0, const wse::GroupPort *groups = nullptr,
    const wse::BarrierTracePort *trace = nullptr, const wse::SaPort *sa = nullptr, const wse::UrmaPort *urma = nullptr
);
uint64_t wse_runtime_used(const WseRun *, uint32_t core);
const WseMemorySection *wse_memory_sections(const WseRun *, uint64_t *count);
uint64_t wse_control_address(const WseRun *, uint32_t core);
void wse_destroy_run(WseRun *);
void wse_cancel_run(WseRun *);
void wse_dma_visible(WseRun *, uint32_t destination_core);
int wse_execute_pe(WseRun *, uint32_t worker);
int wse_execute_core(WseRun *, uint32_t core);
// Physical worker streams precede one stream per Core. UINT32_MAX selects Host preparation.
// WSE_RECEIVER_STREAM selects destination callbacks.
const WseEvent *wse_run_events(const WseRun *, uint32_t worker, uint64_t *count);
uint64_t wse_completed_tasks(const WseRun *);
}
