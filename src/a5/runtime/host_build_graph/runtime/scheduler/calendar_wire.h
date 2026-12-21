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
#include "scheduler/ssbuf.h"

namespace simpler::percounter {

inline constexpr uint32_t CALENDAR_NO_JOIN = UINT32_MAX;
inline constexpr uint32_t CALENDAR_NO_INPUT_OWNER = UINT32_MAX;
inline constexpr uint32_t CALENDAR_COUNT_MASK = 0x00ff'ffff;

inline constexpr uint32_t CALENDAR_JOIN_LANE_MASK = 3;
inline constexpr uint32_t CALENDAR_JOIN_RELEASE_ONLY = 1U << 31;

// Table offsets use the 00 tag. In a packed word bits 0..1 are
// leader + 1 and bit 2 records whether the leader only releases peers.
inline constexpr uint32_t CALENDAR_JOIN_TAG = 3;
inline constexpr uint32_t CALENDAR_JOIN_RELEASE = 4;
inline constexpr uint32_t CALENDAR_JOIN_PAYLOAD_SHIFT = 3;
inline constexpr uint32_t CALENDAR_JOIN_HIGH_SHIFT = 17;
inline constexpr uint32_t CALENDAR_JOIN_LOW_LIMIT = 1U << (CALENDAR_JOIN_HIGH_SHIFT - CALENDAR_JOIN_PAYLOAD_SHIFT);

struct CalendarLocalJoin {
    uint32_t arrive[3];    // One-based ordinal on the corresponding cluster lane, zero if absent.
    uint32_t leader_lane;  // Lane ordinal and optional release-only flag.
};

static_assert(alignof(CalendarLocalJoin) > CALENDAR_JOIN_TAG);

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

// The lane table describes the executable image. The range table describes
// assembly sources and is only read by Host and AICPU.
struct CalendarRangeHeader {
    uint32_t worker_count;
    uint32_t worker_index_offset;
    uint32_t range_offset;
    uint32_t range_count;
    uint32_t patch_offset;
    uint32_t sample_index_offset;
    uint32_t notify_slots_offset;
    uint32_t notify_slots_count;
    uint32_t barrier_kinds_offset{0};  // Barrier operations in DAG order, including cross-group handoffs.
    uint32_t barrier_count{0};
    uint32_t has_deferred_tasks{0};
    uint32_t lanes_offset{0};
    uint32_t boundary_count{0};
    uint32_t boundary_arrivals_offset{0};
    uint32_t boundary_graphs_offset{0};  // One entry per boundary: 1-based Graph invocation, or 0.
    uint32_t graph_order_offset{0};      // Graph invocation ranks in phase execution order.
    uint32_t source_bytes{0};
    uint32_t execution_bytes{0};
    uint32_t initial_graph_invocation{0};  // 1-based Graph invocation at Phase 0, or 0 when Phase 0 is ordinary.
    uint32_t bootstrap_lane_cut{0};        // Initial lane cut embedded within [0, source_bytes), or 0.
    uint64_t progress_notify{0};
    // Independent versioned direct-call Run side-table (0 = disabled, zero overhead on standard paths).
    uint32_t direct_side_table_offset{0};
    uint32_t direct_side_table_bytes{0};
    uint32_t direct_side_table_version{0};
    uint32_t direct_side_table_generation{0};
};

struct CalendarRange {
    uint32_t rows_offset;
    uint32_t row_count;
    uint32_t binding_offset;
    uint32_t sequence_base;
    uint32_t exit_wait_offset;
    uint32_t exit_wait_count;
    uint32_t boundary_before;
    uint32_t pmu_offset;  // Optional, per invocation, one cell per packed row.
    uint32_t dispatch_replica_stride{0};
};

struct CalendarLane {
    uint32_t rows_offset;
    uint32_t row_count;
    uint32_t business_end;  // One past the last business row, zero on an empty lane.
    uint32_t diagnostics_offset;
    uint32_t exit_wait_offset;
    uint32_t exit_wait_count;
    uint32_t flags;
    uint32_t dispatch_replica_stride{0};  // Byte stride between per-die/half-die dispatch replicas.
};

// Host-embedded initial lane prefix descriptor, stored immediately after the
// CalendarLane table when CalendarRangeHeader::bootstrap_lane_cut != 0.
struct CalendarLaneBootstrap {
    uint32_t rows_offset{0};
    uint32_t diagnostics_offset{0};
    uint32_t row_count{0};
    uint32_t range_advance{0};
};

struct CalendarRowDiagnostics {
    uint32_t sample_offset;
    uint32_t pmu_offset;
};

inline constexpr uint32_t CALENDAR_LANE_PLAIN_CALLS = 1U << 0;

enum : uint16_t {
    CALENDAR_EXEC_ROLE_MASK = 3,
    CALENDAR_EXEC_SYNC_START = 1 << 2,
    CALENDAR_EXEC_BARRIER_ONLY_COMPLETION = 1 << 3,  // Host proved this producer publishes no DONE credit.
    CALENDAR_EXEC_CONTROL = 1 << 4,
    // Role 3 is reserved for a lane rendezvous, not a business kernel.
    CALENDAR_EXEC_SYNC_ALL = CALENDAR_EXEC_CONTROL | CALENDAR_EXEC_ROLE_MASK,
    CALENDAR_EXEC_NEXT_SYNC_ALL = 1 << 5,  // The next physical row is a SyncAll control row.
    // On a SyncAll control row, requires the next phase's Graph invocation to be materialized.
    CALENDAR_EXEC_SYNC_GRAPH_ENTRY = 1 << 6,
    CALENDAR_EXEC_PREDICATE = 1 << 6,
    CALENDAR_EXEC_FANIN = 1 << 7,
    CALENDAR_EXEC_INPUT_OWNER = 1 << 8,
    // A Vector follows its sibling or the cluster's Cube exit. A Cube
    // follows the published Vector barrier position in its own cluster.
    CALENDAR_EXEC_INPUT_FOLLOWER = 1 << 9,
    CALENDAR_EXEC_INLINE_WAIT = 1 << 10,  // The sole wait is stored in this row's dispatch.
    // The next business row is an unconditional synchronized call.
    CALENDAR_EXEC_PREFETCH_SUCCESSOR = 1 << 11,
    CALENDAR_EXEC_ZERO_MIX_DELTA = 1 << 12,
    // A row either waits on counters or starts a window, never both.
    CALENDAR_EXEC_PACED_WAIT = 1 << 13,       // wait_count != 0
    CALENDAR_EXEC_WINDOW = 1 << 13,           // wait_count == 0
    CALENDAR_EXEC_BARRIER_RECEIVE = 1 << 14,  // MIX entry on receiving lanes. Handoffs omit task timing.
    CALENDAR_EXEC_COMPLETION_BARRIER = 1 << 15,
};

#if defined(__CCE_AICORE__)
__aicore__
#endif
    inline constexpr bool calendar_row_is_sync_all(uint16_t flags) {
    return (flags & CALENDAR_EXEC_SYNC_ALL) == CALENDAR_EXEC_SYNC_ALL;
}

#if defined(__CCE_AICORE__)
__aicore__
#endif
    inline constexpr bool calendar_row_is_graph_entry_sync(uint16_t flags) {
    return (flags & (CALENDAR_EXEC_SYNC_ALL | CALENDAR_EXEC_SYNC_GRAPH_ENTRY)) ==
           (CALENDAR_EXEC_SYNC_ALL | CALENDAR_EXEC_SYNC_GRAPH_ENTRY);
}

inline constexpr bool calendar_row_prefetchable(uint16_t flags) {
    constexpr uint16_t synchronized = CALENDAR_EXEC_SYNC_START | CALENDAR_EXEC_BARRIER_RECEIVE;
    constexpr uint16_t non_call = CALENDAR_EXEC_CONTROL | CALENDAR_EXEC_PREDICATE;
    return (flags & synchronized) != 0 && (flags & non_call) == 0;
}

inline constexpr uint16_t CALENDAR_EXEC_SEPARATE_INPUT =
    CALENDAR_EXEC_BARRIER_RECEIVE | CALENDAR_EXEC_INPUT_OWNER | CALENDAR_EXEC_INPUT_FOLLOWER | CALENDAR_EXEC_FANIN;

struct alignas(16) CalendarExecutionRow {
    // A SyncAll row encodes a wait-table offset and boundary ordinal in the
    // first two words, then the next phase's sequence base and the wait count.
    uint32_t dispatch_and_barriers;  // The aligned binding offset also carries the barrier kinds and release flag.
    uint32_t mix_delta;              // Join tag or delta, helper begin, or local progress ordinal.
    uint16_t block_index;
    uint16_t block_count;
    uint16_t wait_count;
    uint16_t flags;
};

// Only auxiliary row ordinals have spare bits above their 28-bit payload.
// Without CALENDAR_ROW_AUX, a compact join can use the same bits for peer ordinals.
inline constexpr uint16_t CALENDAR_ROW_AUX =
    CALENDAR_EXEC_ZERO_MIX_DELTA | CALENDAR_EXEC_FANIN | CALENDAR_EXEC_INPUT_OWNER | CALENDAR_EXEC_INPUT_FOLLOWER;
inline constexpr uint32_t CALENDAR_ROW_COLLECT = 1U << 28;
inline constexpr uint32_t CALENDAR_ROW_LOCAL_CUBE = 1U << 29;
inline constexpr uint32_t CALENDAR_ROW_ACTIONS = CALENDAR_ROW_COLLECT | CALENDAR_ROW_LOCAL_CUBE;
static_assert(UINT32_MAX / sizeof(CalendarExecutionRow) < CALENDAR_ROW_COLLECT);

inline constexpr uint32_t CALENDAR_WINDOW_SIZE = 12;

// Window rows carry at most a 16-bit inline join. Bits 16..19 encode
// the number of additional calls, below the independent collect actions.
inline constexpr uint32_t CALENDAR_WINDOW_SHIFT = 16;
inline constexpr uint32_t CALENDAR_WINDOW_MASK = 15;
static_assert(CALENDAR_WINDOW_SIZE <= CALENDAR_WINDOW_MASK + 1);
static_assert((CALENDAR_WINDOW_MASK << CALENDAR_WINDOW_SHIFT) < CALENDAR_ROW_COLLECT);

#if defined(__CCE_AICORE__)
static inline __aicore__ bool percounter_window_row(const __gm__ CalendarExecutionRow &row) {
#else
inline bool percounter_window_row(const CalendarExecutionRow &row) {
#endif
    return (row.flags & CALENDAR_EXEC_WINDOW) && !row.wait_count;
}

#if defined(__CCE_AICORE__)
static inline __aicore__ uint32_t calendar_mix_payload(const __gm__ CalendarExecutionRow &row, uint16_t flags) {
#else
inline uint32_t calendar_mix_payload(const CalendarExecutionRow &row, uint16_t flags) {
#endif
    if ((flags & CALENDAR_EXEC_ZERO_MIX_DELTA) != 0) return 0U;
    if (percounter_window_row(row)) return row.mix_delta & UINT16_MAX;
    return (flags & CALENDAR_ROW_AUX) != 0 ? (row.mix_delta & ~CALENDAR_ROW_ACTIONS) : row.mix_delta;
}

// An ordinary same-engine exit can resume window binding at a new
// hardware entry. A MIX exit prepares the next call individually.
#if defined(__CCE_AICORE__)
__aicore__
#endif
    inline constexpr bool calendar_can_prepare_successor(CalendarBarrierKind kind) {
    return kind == CalendarBarrierKind::Cube || kind == CalendarBarrierKind::Vector || kind == CalendarBarrierKind::Mix;
}

#if defined(__CCE_AICORE__)
static inline __aicore__ bool
calendar_resume_window(CalendarBarrierKind kind, bool cube, const __gm__ CalendarExecutionRow &next) {
#else
inline bool calendar_resume_window(CalendarBarrierKind kind, bool cube, const CalendarExecutionRow &next) {
#endif
    return kind == (cube ? CalendarBarrierKind::Cube : CalendarBarrierKind::Vector) &&
           (next.flags & CALENDAR_EXEC_BARRIER_RECEIVE) && percounter_window_row(next);
}

#if defined(__CCE_AICORE__)
static inline __aicore__ uint32_t calendar_window_length(const __gm__ CalendarExecutionRow &row) {
#else
inline uint32_t calendar_window_length(const CalendarExecutionRow &row) {
#endif
    if (!percounter_window_row(row)) return 0;
    return 1 + ((row.mix_delta >> CALENDAR_WINDOW_SHIFT) & CALENDAR_WINDOW_MASK);
}

#if !defined(__CCE_AICORE__)
inline bool calendar_can_bind(const CalendarExecutionRow &row) {
    const uint16_t flags = row.flags;
    constexpr uint16_t helpers = CALENDAR_EXEC_CONTROL | CALENDAR_EXEC_PREDICATE | CALENDAR_EXEC_FANIN |
                                 CALENDAR_EXEC_INPUT_OWNER | CALENDAR_EXEC_INPUT_FOLLOWER;
    if ((flags & helpers) || row.wait_count) return false;
    if (flags & CALENDAR_EXEC_ZERO_MIX_DELTA) return true;
    const auto word = row.mix_delta;
    const uint32_t tag = word & CALENDAR_JOIN_TAG;
    if (!tag) return false;
    if (word < (1U << CALENDAR_JOIN_PAYLOAD_SHIFT)) return (word & CALENDAR_JOIN_RELEASE) != 0;
    // A compact follower needs only the leader's ordinal. An ordinary
    // leader still interprets the arrival list for its two peers.
    if (!(word & CALENDAR_JOIN_RELEASE) && tag - 1 == (flags & CALENDAR_EXEC_ROLE_MASK)) return false;
    // A receiver must observe its peer before publishing entry to a
    // hardware group. Leave combined waits in the normal interpreter.
    return word <= UINT16_MAX && !(flags & CALENDAR_EXEC_BARRIER_RECEIVE);
}

// A follower needs one 29-bit leader ordinal. A leader needs the two
// peer ordinals (14 and 15 bits) in ascending lane order. A zero result
// requests the original word-aligned table for this row.
inline uint32_t calendar_inline_join(const CalendarLocalJoin &join, uint32_t lane) {
    const auto leader = join.leader_lane & CALENDAR_JOIN_LANE_MASK;
    const bool release_only = (join.leader_lane & CALENDAR_JOIN_RELEASE_ONLY) != 0;
    const uint32_t tag = (leader + 1) | (release_only ? CALENDAR_JOIN_RELEASE : 0U);
    if (leader >= PLATFORM_CORES_PER_BLOCKDIM || !join.arrive[leader] || !join.arrive[lane]) return 0;
    if (lane != leader) {
        const uint32_t sequence = join.arrive[leader];
        return sequence < (1U << 29) ? (sequence << CALENDAR_JOIN_PAYLOAD_SHIFT) | tag : 0;
    }
    if (release_only) return tag;
    const uint32_t low = join.arrive[lane == 0 ? 1 : 0];
    const uint32_t high = join.arrive[lane == 2 ? 1 : 2];
    if (low >= CALENDAR_JOIN_LOW_LIMIT || high >= (1U << 15)) return 0;
    return (high << CALENDAR_JOIN_HIGH_SHIFT) | (low << CALENDAR_JOIN_PAYLOAD_SHIFT) | tag;
}

inline CalendarExecutionRow calendar_resolve_row(CalendarExecutionRow row, uint32_t source, uint32_t binding) {
    row.dispatch_and_barriers += binding;
    if (row.mix_delta != 0 && (row.mix_delta & CALENDAR_JOIN_TAG) == 0 && (row.flags & CALENDAR_ROW_AUX) == 0)
        row.mix_delta += source;
    return row;
}

inline CalendarRowDiagnostics calendar_row_diagnostics(uint32_t sample, uint32_t pmu, uint32_t index) {
    return {
        sample == 0 ? 0 : static_cast<uint32_t>(sample + index * sizeof(CalendarTiming)),
        pmu == 0 ? 0 : static_cast<uint32_t>(pmu + index * sizeof(CalendarPmuCell)),
    };
}
#endif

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
    uint32_t profile_task_id{0};  // Keep the L2 task identity on the binding cache line.
    uint32_t kernel_id{0};
    CalendarWait inline_wait{};
};

static_assert(offsetof(CalendarDispatch, inline_wait) == 48);

inline constexpr uint32_t CALENDAR_DISPATCH_REPLICAS = 4;
struct alignas(128) CalendarDispatchLine {
    CalendarDispatch records[2];
};
static_assert(sizeof(CalendarDispatchLine) == 128);

inline constexpr uint32_t CALENDAR_BARRIER_TAG_MASK = 3;
inline constexpr uint32_t CALENDAR_BARRIER_EXIT_SHIFT = 2;
// With no entry, Cube can prefetch the next binding across its MIX exit.
inline constexpr uint32_t CALENDAR_CUBE_LATE_RELEASE = 1U << 4;
// With an entry tag, the same bit encodes a preceding MIX wait. Both
// cases allow speculative prefetch. The next row determines permission.
inline constexpr uint32_t CALENDAR_MIX_PREFIX = 1U << 4;
// A pure Cube publishes its local row ordinal after returning from the call.
inline constexpr uint32_t CALENDAR_CUBE_PROGRESS = 1U << 5;
// On Vector lanes bit 5 qualifies the prefix as a Vector generation.
inline constexpr uint32_t CALENDAR_VECTOR_PREFIX = 1U << 5;
// On a Vector with no prefix this bit marks a passive hardware arrival.
inline constexpr uint32_t CALENDAR_VECTOR_LOOKAHEAD = 1U << 5;
inline constexpr uint32_t CALENDAR_RELAY_SLOT_SHIFT = 30;
inline constexpr uint32_t CALENDAR_RELAY_PREFIX_SLOT = 0;
inline constexpr uint32_t CALENDAR_RELAY_ENTRY_SLOT = 1;
inline constexpr uint32_t CALENDAR_RELAY_EXIT_SLOT = 2;
// On a Vector follower the untagged ordinal still names its sibling.
// The top two bits of an image row ordinal are always free.
inline constexpr uint32_t CALENDAR_CUBE_EXIT_TOKEN = CALENDAR_RELAY_EXIT_SLOT << CALENDAR_RELAY_SLOT_SHIFT;
static_assert(UINT32_MAX / sizeof(CalendarExecutionRow) < (1U << CALENDAR_RELAY_SLOT_SHIFT));
inline constexpr uint32_t CALENDAR_DISPATCH_OFFSET_MASK = ~(static_cast<uint32_t>(alignof(CalendarDispatch)) - 1);
static_assert((CALENDAR_DISPATCH_OFFSET_MASK & (CALENDAR_CUBE_LATE_RELEASE | CALENDAR_CUBE_PROGRESS)) == 0);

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

#if defined(__CCE_AICORE__)
__aicore__
#endif
    inline constexpr bool calendar_has_prefix(uint32_t barriers, bool cube) {
    return (barriers & CALENDAR_MIX_PREFIX) && (!cube || (barriers & CALENDAR_BARRIER_TAG_MASK));
}

#if defined(__CCE_AICORE__)
__aicore__
#endif
    inline constexpr bool calendar_can_defer_mix_exit(uint32_t barriers, bool cube, bool peer_release) {
    return !(barriers & CALENDAR_BARRIER_TAG_MASK) && !calendar_has_prefix(barriers, cube) && !peer_release;
}

struct CalendarExecutionExtra {
    uint32_t task_id;
    int32_t timing_slot{TASK_TIMING_SLOT_NONE};
    uint64_t predicate_address;
    uint32_t barrier_defer_wait_offset{0};
    uint32_t barrier_defer_wait_count{0};
    uint32_t may_defer{0};
    uint32_t shared_predicate{0};
};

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

struct CalendarDispatchPatch {
    uint32_t dispatch_offsets[3];
    uint32_t predicate_extra_offset;
    uint64_t argument_replica_base;
    uint32_t replica_tensor_count;
    uint32_t dispatch_replica_stride;
};

// =============================================================================
// Versioned Per-Role Direct-Call Run Side-Table (RUN_ABI v1)
// All *_off fields are byte offsets relative to byte 0 of CalendarDirectSideTableHeader.
// =============================================================================
inline constexpr uint32_t CALENDAR_DIRECT_MAGIC = 0x52444248U;  // "HBDR" (LE)
inline constexpr uint32_t CALENDAR_DIRECT_ABI_VERSION = 1U;
inline constexpr uint16_t CALENDAR_DIRECT_EV_VEC_HANDOFF = 5;
inline constexpr uint16_t CALENDAR_DIRECT_EV_CUBE_BARRIER = 8;
inline constexpr uint16_t CALENDAR_DIRECT_EV_VEC_BARRIER = 9;
inline constexpr uint16_t CALENDAR_DIRECT_EV_CUBE_HANDOFF = 10;
inline constexpr uint16_t CALENDAR_DIRECT_FFTS_SAME_MODE = 0x01;
inline constexpr uint16_t CALENDAR_DIRECT_FFTS_CLUSTER_MODE = 0x21;

enum CalendarDirectRole : uint16_t {
    CALENDAR_DIRECT_ROLE_AIC = 0,
    CALENDAR_DIRECT_ROLE_AIV0 = 1,
    CALENDAR_DIRECT_ROLE_AIV1 = 2,
    CALENDAR_DIRECT_ROLE_AIV_PURE = 3,
};

#ifndef SIMPLER_DIRECT_RUN_ROLE_STATUS_V1
#define SIMPLER_DIRECT_RUN_ROLE_STATUS_V1 1
#endif
#ifndef SIMPLER_DIRECT_RUN_ROLE_SHAPE_V1
#define SIMPLER_DIRECT_RUN_ROLE_SHAPE_V1 1
#endif
#ifndef SIMPLER_DIRECT_RUN_ROLE_PREFETCH_ANCHOR_V1
#define SIMPLER_DIRECT_RUN_ROLE_PREFETCH_ANCHOR_V1 1
#endif
#ifndef SIMPLER_DIRECT_RUN_FOLLOWER_OR_V1
#define SIMPLER_DIRECT_RUN_FOLLOWER_OR_V1 1
#endif
#ifndef SIMPLER_DIRECT_RUN_BOUNDED_STACK_V1
#define SIMPLER_DIRECT_RUN_BOUNDED_STACK_V1 1
#endif

enum CalendarDirectRunFlags : uint32_t {
    CALENDAR_DIRECT_RUN_RELOC_SAFE = 1U << 0,
    CALENDAR_DIRECT_RUN_EXT_PUBLISH = 1U << 1,
    CALENDAR_DIRECT_RUN_SELECTIVE_REGS = 1U << 2,
    CALENDAR_DIRECT_RUN_SSA_BLOCK_WIDTH = 1U << 3,
    CALENDAR_DIRECT_RUN_ALLOW_FALLBACK = 1U << 4,
    CALENDAR_DIRECT_RUN_ROLE_STATUS = 1U << 5,
    CALENDAR_DIRECT_RUN_BOUNDED_FRAME = 1U << 6,
    CALENDAR_DIRECT_RUN_FOLLOWER_COUNTER = 1U << 7,
    CALENDAR_DIRECT_RUN_KNOWN_MASK = 0xFFU,
};

enum CalendarDirectRegBits : uint16_t {
    CALENDAR_REG_CTRL_HF32 = 1U << 0,
    CALENDAR_REG_ST_ATOMIC_CFG = 1U << 1,
    CALENDAR_REG_VECTOR_MASK = 1U << 2,
    CALENDAR_REG_LOOP_UBTOOUT = 1U << 3,
    CALENDAR_REG_LOOP_OUTTOUB = 1U << 4,
    CALENDAR_REG_PADDING = 1U << 5,
    CALENDAR_REG_LOOP_OUTTOL1 = 1U << 6,
    CALENDAR_REG_ALL_AIC =
        CALENDAR_REG_CTRL_HF32 | CALENDAR_REG_ST_ATOMIC_CFG | CALENDAR_REG_PADDING | CALENDAR_REG_LOOP_OUTTOL1,
    CALENDAR_REG_ALL_AIV = CALENDAR_REG_CTRL_HF32 | CALENDAR_REG_ST_ATOMIC_CFG | CALENDAR_REG_VECTOR_MASK |
                           CALENDAR_REG_LOOP_UBTOOUT | CALENDAR_REG_LOOP_OUTTOUB,
};

enum CalendarDirectPhaseFlags : uint16_t {
    CALENDAR_PHASE_NEEDS_SSBUF_BLOCK = 1U << 0,
    CALENDAR_PHASE_PUBLISH_GM = 1U << 1,
    CALENDAR_PHASE_EXT_CONSUMER = 1U << 2,
    CALENDAR_PHASE_PURE_VECTOR_AXIS = 1U << 3,
    CALENDAR_PHASE_SYNC_START = 1U << 4,
    CALENDAR_PHASE_KNOWN_MASK = 0x1FU,
};

enum CalendarDirectEdgeKind : uint8_t {
    CALENDAR_EDGE_NONE = 0,
    CALENDAR_EDGE_FFTS_SAME_TYPE = 1,
    CALENDAR_EDGE_FFTS_CLUSTER = 2,
    CALENDAR_EDGE_INTRA_SET = 3,
    CALENDAR_EDGE_INTRA_WAIT = 4,
    CALENDAR_EDGE_MIX_FULL = 5,
    CALENDAR_EDGE_SSBUF_SEQ_PUB = 6,
    CALENDAR_EDGE_SSBUF_SEQ_WAIT = 7,
    CALENDAR_EDGE_SRAM_ADD = 8,
    CALENDAR_EDGE_SRAM_WAIT = 9,
    CALENDAR_EDGE_DDR_STORE_FENCE = 10,
    CALENDAR_EDGE_FOLLOWER_OR = 11,  // SSBUF release OR following SRAM_WAIT
};

enum CalendarDirectEdgeDir : uint8_t {
    CALENDAR_EDGE_DIR_PRE = 0,
    CALENDAR_EDGE_DIR_POST = 1,
};

struct alignas(16) CalendarDirectSideTableHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t total_bytes;
    uint32_t run_count;
    uint32_t run_table_off;
    uint32_t entry_table_off;
    uint32_t entry_count;
    uint32_t lane_dir_off;
    uint32_t span_table_off;
    uint32_t worker_count;
    uint32_t arg_sec_off;
    uint32_t arg_sec_bytes;
    uint32_t phase_sec_off;
    uint32_t phase_sec_bytes;
    uint32_t edge_sec_off;
    uint32_t edge_sec_bytes;
    uint32_t lease_sec_off;
    uint32_t lease_sec_bytes;
    uint32_t sram_slots_off;
    uint32_t sram_slots_count;
    uint64_t plan_layout_hash;
    uint64_t abi_digest;
};

struct alignas(16) CalendarDirectRun {
    uint32_t entry_id;
    uint32_t arg_off;
    uint32_t phase_off;
    uint32_t edge_off;
    uint16_t count;
    uint16_t role;
    uint16_t block;
    uint16_t width;
    uint32_t lease_off;
    uint32_t flags;
};

struct alignas(8) CalendarDirectEntry {
    uint64_t kernel_entry;
    uint32_t kernel_id;
    uint16_t role;
    uint16_t entry_flags;
};

struct alignas(8) CalendarDirectLaneDir {
    uint32_t span_begin;
    uint32_t span_count;
};

struct alignas(8) CalendarDirectLaneSpan {
    uint32_t first_packed_row;
    uint16_t covered_rows;
    uint16_t span_flags;  // Bit 0: active (1=execute Run, 0=fallen back to original rows before start)
    uint32_t run_index;
    uint32_t reserved;
};

struct alignas(8) CalendarDirectPhase {
    uint32_t task_id;
    uint16_t block;
    uint16_t width;
    uint16_t reg_req_mask;
    uint16_t reg_dirty_mask;
    uint16_t phase_flags;
    uint16_t pre_edge_count;
    uint32_t edge_begin;
    uint16_t post_edge_count;
    uint16_t subblock_mask;
    uint32_t kernel_id;
    uint32_t lease_slot_mask;
};

struct alignas(8) CalendarDirectEdge {
    uint8_t kind;
    uint8_t direction;
    uint16_t event_id;
    uint32_t target_value;
    uint64_t addr_or_offset;
};

struct alignas(8) CalendarDirectLease {
    uint16_t worker;
    uint16_t cluster;
    uint16_t subblock;
    uint16_t sram_slot_count;
    uint32_t generation;
    uint32_t sram_slot_begin;
    uint32_t ssbuf_seq_mask;
    uint32_t event_bank_mask;
    uint64_t layout_hash;
};

#if defined(__CCE_AICORE__)
struct alignas(64) CalendarDirectRunInvocation {
    const __gm__ uint8_t *side_table_base;
    const __gm__ CalendarDirectRun *run;
    const __gm__ uint64_t *phase_args;
    const __gm__ CalendarDirectPhase *phases;
    const __gm__ CalendarDirectEdge *edges;
    const __gm__ CalendarDirectLease *lease;
    uint64_t ssbuf_base;
    uint32_t worker;
    uint32_t generation;
};
using PercounterDirectRunFunc = void (*)(
    const __gm__ uint8_t *side_table_base, const __gm__ CalendarDirectRun *run, uint64_t ssbuf_base, uint32_t worker,
    uint32_t generation
);
using PercounterDirectRunStatusFunc = uint64_t (*)(
    const __gm__ uint8_t *side_table_base, const __gm__ CalendarDirectRun *run, uint64_t ssbuf_base, uint32_t worker,
    uint32_t generation
);
inline __aicore__ CalendarDirectRunInvocation calendar_direct_unpack_invocation(
    const __gm__ uint8_t *side_table_base, const __gm__ CalendarDirectRun *run, uint64_t ssbuf_base, uint32_t worker,
    uint32_t generation
) {
    CalendarDirectRunInvocation inv{};
    inv.side_table_base = side_table_base;
    inv.run = run;
    inv.phase_args = reinterpret_cast<const __gm__ uint64_t *>(side_table_base + run->arg_off);
    inv.phases = reinterpret_cast<const __gm__ CalendarDirectPhase *>(side_table_base + run->phase_off);
    inv.edges = run->edge_off != 0 ?
                    reinterpret_cast<const __gm__ CalendarDirectEdge *>(side_table_base + run->edge_off) :
                    nullptr;
    inv.lease = reinterpret_cast<const __gm__ CalendarDirectLease *>(side_table_base + run->lease_off);
    inv.ssbuf_base = ssbuf_base;
    inv.worker = worker;
    inv.generation = generation;
    return inv;
}
#else
struct alignas(64) CalendarDirectRunInvocation {
    const uint8_t *side_table_base;
    const CalendarDirectRun *run;
    const uint64_t *phase_args;
    const CalendarDirectPhase *phases;
    const CalendarDirectEdge *edges;
    const CalendarDirectLease *lease;
    uint64_t ssbuf_base;
    uint32_t worker;
    uint32_t generation;
};
using PercounterDirectRunFunc = void (*)(
    const uint8_t *side_table_base, const CalendarDirectRun *run, uint64_t ssbuf_base, uint32_t worker,
    uint32_t generation
);
using PercounterDirectRunStatusFunc = uint64_t (*)(
    const uint8_t *side_table_base, const CalendarDirectRun *run, uint64_t ssbuf_base, uint32_t worker,
    uint32_t generation
);
inline CalendarDirectRunInvocation calendar_direct_unpack_invocation(
    const uint8_t *side_table_base, const CalendarDirectRun *run, uint64_t ssbuf_base, uint32_t worker,
    uint32_t generation
) {
    CalendarDirectRunInvocation inv{};
    inv.side_table_base = side_table_base;
    inv.run = run;
    inv.phase_args = reinterpret_cast<const uint64_t *>(side_table_base + run->arg_off);
    inv.phases = reinterpret_cast<const CalendarDirectPhase *>(side_table_base + run->phase_off);
    inv.edges =
        run->edge_off != 0 ? reinterpret_cast<const CalendarDirectEdge *>(side_table_base + run->edge_off) : nullptr;
    inv.lease = reinterpret_cast<const CalendarDirectLease *>(side_table_base + run->lease_off);
    inv.ssbuf_base = ssbuf_base;
    inv.worker = worker;
    inv.generation = generation;
    return inv;
}

// Shared fail-closed validator used by Host bind and AICPU pre-START check.
inline bool calendar_direct_role_is_cube(uint16_t role) { return role == CALENDAR_DIRECT_ROLE_AIC; }

inline bool calendar_direct_section_ok(uint32_t off, uint32_t bytes, uint32_t align, uint32_t total_bytes) {
    if (bytes == 0)
        return off == 0 || (off >= sizeof(CalendarDirectSideTableHeader) && off <= total_bytes && (off % align) == 0);
    if (off < sizeof(CalendarDirectSideTableHeader) || (off % align) != 0) return false;
    return uint64_t{off} + uint64_t{bytes} <= uint64_t{total_bytes};
}

inline bool validate_calendar_direct_side_table(
    const uint8_t *side_base, uint32_t side_bytes, uint32_t expected_workers, uint32_t clusters,
    bool require_bound_entries
) {
    if (side_base == nullptr || side_bytes < sizeof(CalendarDirectSideTableHeader) || (side_bytes % 16U) != 0)
        return false;
    const auto &hdr = *reinterpret_cast<const CalendarDirectSideTableHeader *>(side_base);
    if (hdr.magic != CALENDAR_DIRECT_MAGIC || hdr.version != CALENDAR_DIRECT_ABI_VERSION ||
        hdr.total_bytes != side_bytes || hdr.worker_count != expected_workers || clusters == 0 ||
        expected_workers != clusters * PLATFORM_CORES_PER_BLOCKDIM)
        return false;

    const uint64_t run_bytes = uint64_t{hdr.run_count} * sizeof(CalendarDirectRun);
    const uint64_t entry_bytes = uint64_t{hdr.entry_count} * sizeof(CalendarDirectEntry);
    const uint64_t dir_bytes = uint64_t{hdr.worker_count} * sizeof(CalendarDirectLaneDir);
    const uint64_t span_bytes = uint64_t{hdr.run_count} * sizeof(CalendarDirectLaneSpan);
    const uint64_t sram_bytes = uint64_t{hdr.sram_slots_count} * sizeof(uint64_t);
    if (run_bytes > side_bytes || entry_bytes > side_bytes || dir_bytes > side_bytes || span_bytes > side_bytes ||
        sram_bytes > side_bytes)
        return false;

    if ((hdr.arg_sec_bytes % sizeof(uint64_t)) != 0 || (hdr.phase_sec_bytes % sizeof(CalendarDirectPhase)) != 0 ||
        (hdr.edge_sec_bytes % sizeof(CalendarDirectEdge)) != 0 ||
        (hdr.lease_sec_bytes % sizeof(CalendarDirectLease)) != 0)
        return false;

    if (!calendar_direct_section_ok(hdr.run_table_off, static_cast<uint32_t>(run_bytes), 16, side_bytes) ||
        !calendar_direct_section_ok(hdr.entry_table_off, static_cast<uint32_t>(entry_bytes), 8, side_bytes) ||
        !calendar_direct_section_ok(hdr.lane_dir_off, static_cast<uint32_t>(dir_bytes), 8, side_bytes) ||
        !calendar_direct_section_ok(hdr.span_table_off, static_cast<uint32_t>(span_bytes), 8, side_bytes) ||
        !calendar_direct_section_ok(hdr.arg_sec_off, hdr.arg_sec_bytes, 8, side_bytes) ||
        !calendar_direct_section_ok(hdr.phase_sec_off, hdr.phase_sec_bytes, 8, side_bytes) ||
        !calendar_direct_section_ok(hdr.edge_sec_off, hdr.edge_sec_bytes, 8, side_bytes) ||
        !calendar_direct_section_ok(hdr.lease_sec_off, hdr.lease_sec_bytes, 8, side_bytes) ||
        !calendar_direct_section_ok(hdr.sram_slots_off, static_cast<uint32_t>(sram_bytes), 8, side_bytes))
        return false;

    // Pairwise non-overlap across all non-empty sections.
    struct Sec {
        uint64_t lo;
        uint64_t hi;
    };
    Sec secs[9] = {
        {hdr.run_table_off, uint64_t{hdr.run_table_off} + run_bytes},
        {hdr.entry_table_off, uint64_t{hdr.entry_table_off} + entry_bytes},
        {hdr.lane_dir_off, uint64_t{hdr.lane_dir_off} + dir_bytes},
        {hdr.span_table_off, uint64_t{hdr.span_table_off} + span_bytes},
        {hdr.arg_sec_off, uint64_t{hdr.arg_sec_off} + hdr.arg_sec_bytes},
        {hdr.phase_sec_off, uint64_t{hdr.phase_sec_off} + hdr.phase_sec_bytes},
        {hdr.edge_sec_off, uint64_t{hdr.edge_sec_off} + hdr.edge_sec_bytes},
        {hdr.lease_sec_off, uint64_t{hdr.lease_sec_off} + hdr.lease_sec_bytes},
        {hdr.sram_slots_off, uint64_t{hdr.sram_slots_off} + sram_bytes},
    };
    for (int a = 0; a < 9; ++a) {
        if (secs[a].lo == secs[a].hi) continue;
        for (int b = a + 1; b < 9; ++b) {
            if (secs[b].lo == secs[b].hi) continue;
            if (secs[a].lo < secs[b].hi && secs[b].lo < secs[a].hi) return false;
        }
    }

    const auto *runs =
        hdr.run_count ? reinterpret_cast<const CalendarDirectRun *>(side_base + hdr.run_table_off) : nullptr;
    const auto *entries =
        hdr.entry_count ? reinterpret_cast<const CalendarDirectEntry *>(side_base + hdr.entry_table_off) : nullptr;
    const auto *dirs = reinterpret_cast<const CalendarDirectLaneDir *>(side_base + hdr.lane_dir_off);
    const auto *spans =
        hdr.run_count ? reinterpret_cast<const CalendarDirectLaneSpan *>(side_base + hdr.span_table_off) : nullptr;
    const auto *sram_slots =
        hdr.sram_slots_count ? reinterpret_cast<const uint64_t *>(side_base + hdr.sram_slots_off) : nullptr;

    // Validate entry table roles & bound pointers.
    for (uint32_t e = 0; e < hdr.entry_count; ++e) {
        if (entries[e].role > CALENDAR_DIRECT_ROLE_AIV_PURE) return false;
        if ((entries[e].entry_flags & ~3U) != 0) return false;
        if (require_bound_entries && entries[e].kernel_entry == 0) return false;
    }

    // Validate every worker's lane spans and referenced Runs.
    // Non-empty worker span slices must partition [0, hdr.run_count) disjointly in worker order.
    uint32_t expected_span_begin = 0;
    for (uint32_t w = 0; w < hdr.worker_count; ++w) {
        const auto &dir = dirs[w];
        if (dir.span_count != 0 && dir.span_begin != expected_span_begin) return false;
        if (uint64_t{dir.span_begin} + uint64_t{dir.span_count} > hdr.run_count) return false;
        expected_span_begin += dir.span_count;
        uint32_t prev_end = 0;
        const bool worker_is_cube = (w < clusters);
        const uint32_t expected_cluster = worker_is_cube ? w : (w - clusters) / PLATFORM_AIV_CORES_PER_BLOCKDIM;
        const uint32_t expected_subblock = worker_is_cube ? 0U : (w - clusters) % PLATFORM_AIV_CORES_PER_BLOCKDIM;
        for (uint32_t s = 0; s < dir.span_count; ++s) {
            const auto &sp = spans[dir.span_begin + s];
            if (sp.reserved != 0 || (sp.span_flags & ~1U) != 0 || sp.covered_rows == 0 || sp.run_index >= hdr.run_count)
                return false;
            if (s > 0 && sp.first_packed_row < prev_end) return false;
            if (uint64_t{sp.first_packed_row} + sp.covered_rows > UINT32_MAX) return false;
            prev_end = sp.first_packed_row + sp.covered_rows;
            const auto &run = runs[sp.run_index];
            if (run.count != sp.covered_rows || run.entry_id >= hdr.entry_count ||
                run.role > CALENDAR_DIRECT_ROLE_AIV_PURE || (run.flags & ~CALENDAR_DIRECT_RUN_KNOWN_MASK) != 0)
                return false;
            if (calendar_direct_role_is_cube(run.role) != worker_is_cube) return false;
            if (calendar_direct_role_is_cube(entries[run.entry_id].role) != worker_is_cube) return false;

            // Validate arg, phase, lease bounds inside their sections.
            const uint64_t arg_end = uint64_t{run.arg_off} + uint64_t{run.count} * sizeof(uint64_t);
            if ((run.arg_off % 8U) != 0 || run.arg_off < hdr.arg_sec_off ||
                arg_end > uint64_t{hdr.arg_sec_off} + hdr.arg_sec_bytes)
                return false;
            const uint64_t phase_end = uint64_t{run.phase_off} + uint64_t{run.count} * sizeof(CalendarDirectPhase);
            if ((run.phase_off % 8U) != 0 || run.phase_off < hdr.phase_sec_off ||
                phase_end > uint64_t{hdr.phase_sec_off} + hdr.phase_sec_bytes)
                return false;
            const uint64_t lease_end = uint64_t{run.lease_off} + sizeof(CalendarDirectLease);
            if ((run.lease_off % 8U) != 0 || run.lease_off < hdr.lease_sec_off ||
                lease_end > uint64_t{hdr.lease_sec_off} + hdr.lease_sec_bytes)
                return false;

            if ((run.flags & CALENDAR_DIRECT_RUN_BOUNDED_FRAME) &&
                (!worker_is_cube || !(run.flags & CALENDAR_DIRECT_RUN_ROLE_STATUS)))
                return false;
            const auto &lease = *reinterpret_cast<const CalendarDirectLease *>(side_base + run.lease_off);
            if (lease.worker != w || lease.cluster != expected_cluster || lease.subblock != expected_subblock)
                return false;
            if (uint64_t{lease.sram_slot_begin} + lease.sram_slot_count > hdr.sram_slots_count) return false;

            const auto *phases = reinterpret_cast<const CalendarDirectPhase *>(side_base + run.phase_off);
            for (uint16_t p = 0; p < run.count; ++p) {
                const auto &ph = phases[p];
                if ((ph.phase_flags & ~CALENDAR_PHASE_KNOWN_MASK) != 0) return false;
                const uint32_t n_edges = uint32_t{ph.pre_edge_count} + uint32_t{ph.post_edge_count};
                if (n_edges == 0) continue;
                if (run.edge_off < hdr.edge_sec_off || (run.edge_off % 8U) != 0) return false;
                const uint64_t edge_start =
                    uint64_t{run.edge_off} + uint64_t{ph.edge_begin} * sizeof(CalendarDirectEdge);
                const uint64_t edge_end = edge_start + uint64_t{n_edges} * sizeof(CalendarDirectEdge);
                if (edge_end > uint64_t{hdr.edge_sec_off} + hdr.edge_sec_bytes) return false;
                const auto *edges = reinterpret_cast<const CalendarDirectEdge *>(side_base + edge_start);
                for (uint32_t ei = 0; ei < n_edges; ++ei) {
                    const auto &ed = edges[ei];
                    if (ed.kind == CALENDAR_EDGE_NONE || ed.kind > CALENDAR_EDGE_FOLLOWER_OR || ed.direction > 1)
                        return false;
                    if (ed.kind == CALENDAR_EDGE_FFTS_SAME_TYPE) {
                        const uint16_t expected_ev =
                            worker_is_cube ? CALENDAR_DIRECT_EV_CUBE_BARRIER : CALENDAR_DIRECT_EV_VEC_BARRIER;
                        if (ed.event_id != expected_ev) return false;
                    } else if (ed.kind == CALENDAR_EDGE_FFTS_CLUSTER) {
                        if (ed.event_id != CALENDAR_DIRECT_EV_VEC_HANDOFF &&
                            ed.event_id != CALENDAR_DIRECT_EV_CUBE_HANDOFF)
                            return false;
                    } else if (ed.kind == CALENDAR_EDGE_INTRA_SET || ed.kind == CALENDAR_EDGE_INTRA_WAIT) {
                        const bool bank0 = ed.event_id >= 4 && ed.event_id <= 15;
                        const bool bank1 = ed.event_id >= 20 && ed.event_id <= 31;
                        if (!bank0 && !bank1) return false;
                        if ((lease.event_bank_mask & (1U << ed.event_id)) == 0) return false;
                    } else if (ed.kind == CALENDAR_EDGE_MIX_FULL) {
                        const uint16_t expected_ev =
                            worker_is_cube ? CALENDAR_DIRECT_EV_CUBE_BARRIER : CALENDAR_DIRECT_EV_VEC_BARRIER;
                        const uint32_t need_mask = worker_is_cube ? ((1U << 6) | (1U << 7) | (1U << 22) | (1U << 23)) :
                                                                    ((1U << 6) | (1U << 7));
                        if (ed.event_id != expected_ev || (lease.event_bank_mask & need_mask) != need_mask)
                            return false;
                    } else if (ed.kind == CALENDAR_EDGE_SSBUF_SEQ_PUB || ed.kind == CALENDAR_EDGE_SSBUF_SEQ_WAIT ||
                               ed.kind == CALENDAR_EDGE_FOLLOWER_OR) {
                        if (ed.kind == CALENDAR_EDGE_FOLLOWER_OR &&
                            (worker_is_cube || !(run.flags & CALENDAR_DIRECT_RUN_FOLLOWER_COUNTER) ||
                             ei + 1 >= ph.pre_edge_count || ed.direction != CALENDAR_EDGE_DIR_PRE ||
                             edges[ei + 1].kind != CALENDAR_EDGE_SRAM_WAIT ||
                             edges[ei + 1].direction != CALENDAR_EDGE_DIR_PRE))
                            return false;
                        if (ed.target_value == 0 || (ed.addr_or_offset % 4U) != 0 ||
                            ed.addr_or_offset < PERCOUNTER_SSBUF_REGION_OFFSET ||
                            ed.addr_or_offset + sizeof(uint32_t) > PLATFORM_SSBUF_SIZE)
                            return false;
                    } else if (ed.kind == CALENDAR_EDGE_SRAM_ADD || ed.kind == CALENDAR_EDGE_SRAM_WAIT) {
                        if (ed.target_value > CALENDAR_COUNT_MASK) return false;
                        if (require_bound_entries) {
                            bool in_lease = false;
                            for (uint32_t k = 0; k < lease.sram_slot_count; ++k) {
                                if (sram_slots[lease.sram_slot_begin + k] == ed.addr_or_offset &&
                                    ed.addr_or_offset != 0) {
                                    in_lease = true;
                                    break;
                                }
                            }
                            if (!in_lease) return false;
                        }
                    }
                }
            }
        }
    }
    return expected_span_begin == hdr.run_count;
}
#endif

static_assert(sizeof(CalendarRangeHeader) == 104);
static_assert(sizeof(CalendarDirectSideTableHeader) == 96);
static_assert(
    std::is_trivially_copyable_v<CalendarDirectSideTableHeader> &&
    std::is_standard_layout_v<CalendarDirectSideTableHeader>
);
static_assert(sizeof(CalendarDirectRun) == 32);
static_assert(std::is_trivially_copyable_v<CalendarDirectRun> && std::is_standard_layout_v<CalendarDirectRun>);
static_assert(offsetof(CalendarDirectRun, entry_id) == 0);
static_assert(offsetof(CalendarDirectRun, arg_off) == 4);
static_assert(offsetof(CalendarDirectRun, phase_off) == 8);
static_assert(offsetof(CalendarDirectRun, edge_off) == 12);
static_assert(offsetof(CalendarDirectRun, count) == 16);
static_assert(offsetof(CalendarDirectRun, role) == 18);
static_assert(offsetof(CalendarDirectRun, block) == 20);
static_assert(offsetof(CalendarDirectRun, width) == 22);
static_assert(offsetof(CalendarDirectRun, lease_off) == 24);
static_assert(offsetof(CalendarDirectRun, flags) == 28);
static_assert(sizeof(CalendarDirectEntry) == 16);
static_assert(std::is_trivially_copyable_v<CalendarDirectEntry> && std::is_standard_layout_v<CalendarDirectEntry>);
static_assert(sizeof(CalendarDirectLaneDir) == 8);
static_assert(std::is_trivially_copyable_v<CalendarDirectLaneDir> && std::is_standard_layout_v<CalendarDirectLaneDir>);
static_assert(sizeof(CalendarDirectLaneSpan) == 16);
static_assert(
    std::is_trivially_copyable_v<CalendarDirectLaneSpan> && std::is_standard_layout_v<CalendarDirectLaneSpan>
);
static_assert(sizeof(CalendarDirectPhase) == 32);
static_assert(std::is_trivially_copyable_v<CalendarDirectPhase> && std::is_standard_layout_v<CalendarDirectPhase>);
static_assert(sizeof(CalendarDirectEdge) == 16);
static_assert(std::is_trivially_copyable_v<CalendarDirectEdge> && std::is_standard_layout_v<CalendarDirectEdge>);
static_assert(sizeof(CalendarDirectLease) == 32);
static_assert(std::is_trivially_copyable_v<CalendarDirectLease> && std::is_standard_layout_v<CalendarDirectLease>);
static_assert(sizeof(CalendarDirectRunInvocation) == 64);
static_assert(std::is_trivially_copyable_v<CalendarRangeHeader> && std::is_standard_layout_v<CalendarRangeHeader>);
static_assert(sizeof(CalendarRange) == 36);
static_assert(sizeof(CalendarLane) == 32);
static_assert(std::is_trivially_copyable_v<CalendarLane> && std::is_standard_layout_v<CalendarLane>);
static_assert(sizeof(CalendarLaneBootstrap) == 16);
static_assert(std::is_trivially_copyable_v<CalendarLaneBootstrap> && std::is_standard_layout_v<CalendarLaneBootstrap>);
static_assert(sizeof(CalendarRowDiagnostics) == 8);
static_assert(sizeof(CalendarExecutionRow) == 16);
static_assert(std::is_trivially_copyable_v<CalendarExecutionRow> && std::is_standard_layout_v<CalendarExecutionRow>);
static_assert(sizeof(CalendarDispatch) == CALENDAR_PREFETCH_LINE_BYTES);
static_assert(std::is_trivially_copyable_v<CalendarDispatch> && std::is_standard_layout_v<CalendarDispatch>);
static_assert(sizeof(CalendarArgumentPrefetch) == 8);
static_assert(sizeof(CalendarExecutionExtra) == 32);
static_assert(
    std::is_trivially_copyable_v<CalendarExecutionExtra> && std::is_standard_layout_v<CalendarExecutionExtra>
);
static_assert(sizeof(CalendarWait) == 16);

}  // namespace simpler::percounter
