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
/**
 * The percounter scheduler's GM wire structs, shared by the host that builds
 * them, the AICPU that publishes the topology into them, and the AICore lanes
 * that read them.
 *
 * Host-only planning (the layout planner and the table builder) lives in
 * host/region_plan.h; this header is compiled by the AICore
 * target too, so it includes nothing host-only.
 *
 * Calendar table offsets, including notify_slots_offset, are relative to
 * the start of their calendar image. PercounterControl::calendar_offset
 * locates the range calendar from the scheduler control block. After binding,
 * commands and addresses identify device memory or SoC SRAM MMIO addresses.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "common/device_phase.h"
#include "common/platform_config.h"

namespace simpler::percounter {

inline constexpr uint32_t CALENDAR_NO_JOIN = UINT32_MAX;
inline constexpr uint32_t CALENDAR_NO_INPUT_OWNER = UINT32_MAX;
inline constexpr uint32_t CALENDAR_COUNT_MASK = 0x00ff'ffff;

inline constexpr uint32_t CALENDAR_JOIN_LANE_MASK = 3;
inline constexpr uint32_t CALENDAR_JOIN_RELEASE_ONLY = 1U << 31;

struct CalendarLocalJoin {
    uint32_t arrive[3];    // One-based ordinal on the corresponding cluster lane, zero if absent.
    uint32_t leader_lane;  // Lane ordinal and optional release-only flag.
};

// The producer writes the first line and the defer resolver writes the second.
struct alignas(64) CalendarTiming {
    uint64_t start;
    uint64_t end;
    uint64_t defer_register;
    alignas(64) uint64_t defer_completion;
};

static_assert(sizeof(CalendarLocalJoin) == 16);
static_assert(sizeof(CalendarTiming) == 128);

enum class CalendarPmuPublication : uint32_t { Empty, Executed, Skipped };

struct alignas(64) CalendarPmuCell {
    uint64_t total_cycles;
    uint32_t counters[PMU_COUNTER_COUNT_A5];
    uint16_t kernel_id;  // Bound by Host, unchanged by the producer.
    CalendarPmuPublication publication;
};

static_assert(sizeof(CalendarPmuCell) == 64);

enum class CalendarBarrierKind : uint32_t { None, Cube, Vector, Mix, CubeToMix, VectorToMix };

inline constexpr bool calendar_barrier_participant(CalendarBarrierKind kind, bool cube) {
    return kind == CalendarBarrierKind::Mix || kind == CalendarBarrierKind::CubeToMix ||
           kind == CalendarBarrierKind::VectorToMix ||
           kind == (cube ? CalendarBarrierKind::Cube : CalendarBarrierKind::Vector);
}

// Per-core ranges reference shared logical rows and per-invocation bindings.
struct CalendarRangeHeader {
    uint32_t worker_count;
    uint32_t worker_index_offset;
    uint32_t range_offset;
    uint32_t range_count;
    uint32_t patch_offset;
    uint32_t sample_index_offset;
    uint32_t notify_slots_offset;
    uint32_t notify_slots_count;
    uint32_t peer_endpoints_offset{0};  // One binding per logical worker when a peer edge exists.
    uint32_t peer_fanouts_offset{0};    // List of distinct SPMD multicast destination sets.
    uint32_t barrier_kinds_offset{0};   // Barrier operations in DAG order, including cross-group handoffs.
    uint32_t barrier_count{0};
    uint32_t has_deferred_tasks{0};
    uint32_t graph_row_gates_offset{0};
    uint32_t graph_row_gates_count{0};
};

struct alignas(32) CalendarRange {
    uint32_t rows_offset;
    uint32_t row_count;
    uint32_t binding_offset;
    uint32_t entry_wait_offset;
    uint32_t entry_wait_count;
    uint32_t sequence_base;
    uint64_t tail_add_cmd;
    uint32_t exit_wait_offset;
    uint32_t exit_wait_count;
    uint32_t graph_shell_id;
    uint32_t phase_row_offset;  // Rows on this worker before this range, within this phase.
    uint32_t pmu_offset;        // Optional, per invocation, one cell per packed row.
    uint32_t flags;
    uint32_t graph_row_gate_index{0};
};

inline constexpr uint32_t CALENDAR_RANGE_PLAIN_CALLS = 1U << 0;

enum : uint16_t {
    CALENDAR_EXEC_ROLE_MASK = 3,
    CALENDAR_EXEC_SYNC_START = 1 << 2,
    CALENDAR_EXEC_SPMD_DEFER_ONLY = 1 << 3,
    CALENDAR_EXEC_CONTROL = 1 << 4,
    CALENDAR_EXEC_SINK = 1 << 5,
    CALENDAR_EXEC_PREDICATE = 1 << 6,
    CALENDAR_EXEC_FANIN = 1 << 7,
    CALENDAR_EXEC_INPUT_OWNER = 1 << 8,
    CALENDAR_EXEC_INPUT_FOLLOWER = 1 << 9,
    CALENDAR_EXEC_PEER = 1 << 10,
    CALENDAR_EXEC_SPMD_WAIT = 1 << 11,
    CALENDAR_EXEC_SPMD_SEND = 1 << 12,
    CALENDAR_EXEC_PACED_WAIT = 1 << 13,
    CALENDAR_EXEC_BARRIER_RECEIVE = 1 << 14,  // MIX entry on receiving lanes. Handoffs omit task timing.
    CALENDAR_EXEC_COMPLETION_BARRIER = 1 << 15,
};

inline constexpr uint16_t CALENDAR_EXEC_SEPARATE_INPUT = CALENDAR_EXEC_BARRIER_RECEIVE | CALENDAR_EXEC_INPUT_OWNER |
                                                         CALENDAR_EXEC_INPUT_FOLLOWER | CALENDAR_EXEC_FANIN |
                                                         CALENDAR_EXEC_PEER | CALENDAR_EXEC_SPMD_WAIT;

struct CalendarGraphRowGate {
    uint32_t invocation_rank;
    uint32_t need;
};
static_assert(sizeof(CalendarGraphRowGate) == 8);
static_assert(std::is_trivially_copyable_v<CalendarGraphRowGate> && std::is_standard_layout_v<CalendarGraphRowGate>);

struct alignas(16) CalendarExecutionRow {
    uint32_t dispatch_and_barriers;  // The aligned binding offset also carries the barrier kinds and release flag.
    uint32_t mix_delta;              // Join delta, helper begin, or a follower's input owner ordinal.
    uint16_t block_index;
    uint16_t block_count;
    uint16_t wait_count;
    uint16_t flags;
};

inline constexpr uint32_t CALENDAR_PREFETCH_LINE_BYTES = 64;

struct CalendarArgumentPrefetch {
    uint32_t tensor_distance;  // Backward byte offset from the argument vector to the first descriptor.
    uint16_t argument_bytes;
    uint16_t tensor_bytes;
};

inline constexpr uint64_t calendar_argument_prefetch_word(CalendarArgumentPrefetch prefetch) {
    return uint64_t{prefetch.tensor_distance} | (uint64_t{prefetch.argument_bytes} << 32) |
           (uint64_t{prefetch.tensor_bytes} << 48);
}

#if defined(__CCE_AICORE__)
__aicore__
#endif
    inline constexpr CalendarArgumentPrefetch calendar_decode_argument_prefetch(uint64_t word) {
    return {static_cast<uint32_t>(word), static_cast<uint16_t>(word >> 32), static_cast<uint16_t>(word >> 48)};
}

struct alignas(16) CalendarWait {
    uint64_t read_cmd;
    uint64_t target;
};

struct alignas(CALENDAR_PREFETCH_LINE_BYTES) CalendarDispatch {
    uint64_t kernel_entry;
    uint64_t args_address;
    uint64_t done_add_cmd;
    uint32_t waits_offset;
    uint32_t extra_offset;
    uint64_t prefetch_word{0};
    CalendarWait inline_wait{};
};

inline constexpr uint32_t CALENDAR_BARRIER_TAG_MASK = 3;
inline constexpr uint32_t CALENDAR_BARRIER_EXIT_SHIFT = 2;
// A MIX producer has a same-range successor whose only pending input is this release.
inline constexpr uint32_t CALENDAR_CUBE_LATE_RELEASE = 1U << 4;
inline constexpr uint32_t CALENDAR_DISPATCH_OFFSET_MASK = ~(static_cast<uint32_t>(alignof(CalendarDispatch)) - 1);
// Unified Graph rows require publication before any access to their dispatch.
inline constexpr uint32_t CALENDAR_EXEC_GRAPH_BODY = 1U << 5;
static_assert((CALENDAR_DISPATCH_OFFSET_MASK & (CALENDAR_CUBE_LATE_RELEASE | CALENDAR_EXEC_GRAPH_BODY)) == 0);

#if defined(__CCE_AICORE__)
__aicore__
#endif
    inline constexpr uint32_t calendar_dispatch_offset(uint32_t packed) {
    return packed & CALENDAR_DISPATCH_OFFSET_MASK;
}

#if defined(__CCE_AICORE__)
__aicore__
#endif
    inline constexpr CalendarBarrierKind calendar_decode_barrier(uint32_t tag, bool cube, bool entry) {
    if (tag == 1) return CalendarBarrierKind::Mix;
    if (tag == 2) return cube ? CalendarBarrierKind::Cube : CalendarBarrierKind::Vector;
    if (tag == 3) return cube == entry ? CalendarBarrierKind::VectorToMix : CalendarBarrierKind::CubeToMix;
    return CalendarBarrierKind::None;
}

struct CalendarExecutionExtra {
    uint32_t task_id;
    uint32_t local_task_id;
    int32_t shell_task_id;
    int32_t timing_slot{TASK_TIMING_SLOT_NONE};
    uint64_t shell_add_cmd;
    uint64_t predicate_address;
    uint32_t barrier_defer_wait_offset{0};
    uint32_t barrier_defer_wait_count{0};
    uint32_t may_defer{0};
};

// Only a selected dispatch has this larger extra. Worker numbers and ordinals
// are static; startup binds the actual register and two launch-local tokens.
struct CalendarPeerExtra {
    CalendarExecutionExtra execution;
    uint32_t sends_offset;
    uint16_t send_count;
    uint16_t input_count;
};

struct CalendarPeerSend {
    uint32_t worker;
    uint32_t ordinal;
};

// SPMD endpoints receive change notifications. The completion counter supplies the proof.
inline constexpr uint32_t CALENDAR_PEER_SPMD_ENDPOINT = UINT32_MAX;

struct CalendarPeerEndpoint {
    uint64_t address;
    uint32_t token_base;
    uint32_t input_count;
};

// Each header is followed by three packed arrays: addresses (u64), token bases
// (u32), and immutable logical workers (u32). Only startup writes the first two.
struct CalendarPeerFanout {
    uint32_t previous_offset;
    uint16_t count;
    uint16_t burst_count;
    uint64_t common_token_base;  // UINT64_MAX when different destinations need different tokens.
};
// With a common token the launch binder can store a short burst list in the
// otherwise unused per-target token-base array.
struct CalendarPeerBurst {
    uint64_t start;
    uint32_t stride_bytes;
    uint32_t targets;
};
static_assert(sizeof(CalendarPeerBurst) == 16);
inline constexpr size_t CALENDAR_FANOUT_TARGET_BYTES = sizeof(uint64_t) + 2 * sizeof(uint32_t);

enum : uint64_t {
    CALENDAR_WAIT_FUSED_FANIN = 0,
    CALENDAR_WAIT_NOTIFY = 1,
    CALENDAR_WAIT_GM_TARGET = 2,
    CALENDAR_WAIT_DEFER = 3,
    CALENDAR_WAIT_TAG_MASK = 3,
};

inline constexpr uint32_t CALENDAR_FANIN_TASKS_PER_LANE = 4;
inline constexpr uint32_t CALENDAR_FUSED_FANIN_MAX_PRODUCERS = 4;

inline constexpr uint32_t CALENDAR_FOLLOWER_DONE_INTERVAL = 64;
inline constexpr uint32_t CALENDAR_FOLLOWER_FANIN_INTERVAL = 2 * CALENDAR_FOLLOWER_DONE_INTERVAL;

struct CalendarSpmdPeerExtra {
    CalendarExecutionExtra execution;
    CalendarWait completion;
    uint32_t single_worker;  // Used only by a single-target notification.
    uint32_t target_count;
    uint32_t token_begin;
    uint32_t fanout_offset;
};

struct CalendarDispatchPatch {
    uint32_t dispatch_offsets[3];
    uint32_t predicate_extra_offset;
};

static_assert(sizeof(CalendarRangeHeader) == 60 && sizeof(CalendarPeerFanout) == 16);
static_assert(std::is_trivially_copyable_v<CalendarRangeHeader> && std::is_standard_layout_v<CalendarRangeHeader>);
static_assert(sizeof(CalendarRange) == 64);
static_assert(sizeof(CalendarExecutionRow) == 16);
static_assert(std::is_trivially_copyable_v<CalendarExecutionRow> && std::is_standard_layout_v<CalendarExecutionRow>);
static_assert(sizeof(CalendarDispatch) == CALENDAR_PREFETCH_LINE_BYTES);
static_assert(std::is_trivially_copyable_v<CalendarDispatch> && std::is_standard_layout_v<CalendarDispatch>);
static_assert(sizeof(CalendarArgumentPrefetch) == 8);
static_assert(sizeof(CalendarExecutionExtra) == 48);
static_assert(
    std::is_trivially_copyable_v<CalendarExecutionExtra> && std::is_standard_layout_v<CalendarExecutionExtra>
);
static_assert(sizeof(CalendarPeerExtra) == 56 && offsetof(CalendarPeerExtra, execution) == 0);
static_assert(std::is_trivially_copyable_v<CalendarPeerExtra> && std::is_standard_layout_v<CalendarPeerExtra>);
static_assert(sizeof(CalendarPeerEndpoint) == 16 && sizeof(CalendarPeerSend) == 8);
static_assert(sizeof(CalendarWait) == 16);
static_assert(sizeof(CalendarSpmdPeerExtra) == 80 && offsetof(CalendarSpmdPeerExtra, execution) == 0);
static_assert(std::is_trivially_copyable_v<CalendarSpmdPeerExtra> && std::is_standard_layout_v<CalendarSpmdPeerExtra>);

}  // namespace simpler::percounter
