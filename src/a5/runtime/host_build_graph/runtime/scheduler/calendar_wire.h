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
 * Sample offsets are relative to PercounterControl::calendar_sample_base.
 * Other table offsets are relative to the start of their calendar image.
 * PercounterControl::calendar_offset locates the range calendar from
 * the scheduler control block. After binding,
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

// Only the terminal callback can publish a successful sample.
struct alignas(64) CalendarSampleHeader {
    uint32_t complete;
};

static_assert(sizeof(CalendarSampleHeader) == 64);
static_assert(std::is_trivially_copyable_v<CalendarSampleHeader> && std::is_standard_layout_v<CalendarSampleHeader>);

// The producer writes the first line and the defer resolver writes the second.
struct alignas(64) CalendarTiming {
    uint64_t start;
    uint64_t end;
    uint64_t defer_register;
    alignas(64) uint64_t defer_completion;
};

static_assert(sizeof(CalendarLocalJoin) == 16);
static_assert(sizeof(CalendarTiming) == 128);
static_assert(std::is_trivially_copyable_v<CalendarTiming> && std::is_standard_layout_v<CalendarTiming>);

inline constexpr bool calendar_sample_region(uint64_t base, uint32_t bytes) {
    if (!bytes) return base == 0;
    return base != 0 && base % alignof(CalendarSampleHeader) == 0 && base <= UINT64_MAX - bytes &&
           bytes > sizeof(CalendarSampleHeader) && (bytes - sizeof(CalendarSampleHeader)) % sizeof(CalendarTiming) == 0;
}

#if defined(__CCE_AICORE__)
__aicore__
#endif
    inline constexpr bool calendar_sample_span(uint32_t offset, uint32_t count, uint32_t bytes) {
    return count && offset >= sizeof(CalendarSampleHeader) &&
           (offset - sizeof(CalendarSampleHeader)) % sizeof(CalendarTiming) == 0 && offset <= bytes &&
           count <= (bytes - offset) / sizeof(CalendarTiming);
}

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

// The low 24 bits hold ADD credits. The high byte counts sticky defer bits.
struct CalendarChain {
    uint32_t demand;
    uint32_t end;  // Exclusive member index in this span.
};

struct CalendarChainMember {
    uint32_t task;
    uint32_t target;
    uint32_t defer_bit;
};

struct CalendarCompletionUse {
    uint32_t task;
    uint32_t offset;  // Bit 0 selects an inline wait replicated with its dispatch.
};

struct CalendarCompletionRange {
    uint32_t chains;
    uint32_t chain_count;
    uint32_t members;
    uint32_t task_base;
    uint32_t uses;
    uint32_t use_count;
    uint32_t replica_stride;
};

static_assert(std::is_trivially_copyable_v<CalendarChain> && std::is_standard_layout_v<CalendarChain>);
static_assert(std::is_trivially_copyable_v<CalendarChainMember> && std::is_standard_layout_v<CalendarChainMember>);
static_assert(std::is_trivially_copyable_v<CalendarCompletionUse> && std::is_standard_layout_v<CalendarCompletionUse>);
static_assert(
    std::is_trivially_copyable_v<CalendarCompletionRange> && std::is_standard_layout_v<CalendarCompletionRange>
);

// AICore consumes the assembled lanes. Each ordinary stretch or Graph
// invocation references one immutable slice table shared by all its uses.
struct CalendarHeader {
    uint32_t worker_count;
    uint32_t span_offset;
    uint32_t span_count;
    uint32_t patch_offset;  // CalendarGraphBinding per invocation, indexed by rank.
    uint32_t sample_bytes;  // Includes CalendarSampleHeader. Zero disables sampling.
    uint32_t notify_slots_offset;
    uint32_t notify_slots_count;
    uint32_t barrier_kinds_offset{0};  // Barrier operations in DAG order, including cross-group handoffs.
    uint32_t barrier_count{0};
    uint32_t has_deferred_tasks{0};
    uint32_t lanes_offset{0};
    uint32_t boundary_count{0};
    uint32_t boundary_arrivals_offset{0};
    uint32_t boundary_graphs_offset{0};  // One entry per boundary: 1-based Graph invocation, or 0.
    uint32_t graph_order_offset{0};      // Graph invocation ranks in execution order.
    uint32_t source_bytes{0};
    uint32_t execution_bytes{0};
    uint32_t initial_graph_invocation{0};  // Leading Graph rank plus one, or zero for an ordinary prologue.
    uint32_t bootstrap_lane_cut{0};        // Initial cut assembled by the bootstrap workers, or 0.
    uint64_t progress_notify{0};
    uint32_t completion_ranges{0};
    uint32_t completion_slots{0};
    uint32_t prefix_offset{0};
    uint32_t split_chains{0};
    uint32_t outer_patches{0};  // Only needed if an ordinary chain can switch slots.
    uint32_t outer_bindings{0};
    uint32_t outer_stride{0};
    uint32_t dispatch_offset{0};
    uint32_t replica_stride{0};
    uint32_t graph_output_end{0};
};

struct CalendarLaneSlice {
    uint32_t first;
    uint32_t count;
};

struct CalendarSpanRecord {
    uint32_t slices_offset;
    uint32_t rows_offset;
    uint32_t row_count;
    uint32_t binding_offset;
    uint32_t sequence_base;
    uint32_t exit_worker;
    uint32_t exit_wait_offset;
    uint32_t exit_wait_count;
    uint32_t sample_offset;
    uint32_t pmu_offset;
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
    uint32_t tensor_distance;  // Backward distance, or zero to read the first descriptor address from args[0].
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
    inline constexpr bool
    calendar_can_stage_launch_handoff(uint32_t packed, uint32_t blocks, uint32_t clusters, bool cube) {
    const auto exit = (packed >> CALENDAR_BARRIER_EXIT_SHIFT) & CALENDAR_BARRIER_TAG_MASK;
    return blocks != clusters || calendar_decode_barrier(exit, cube, false) != CalendarBarrierKind::Mix;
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

inline constexpr uint32_t CALENDAR_MAY_DEFER = 1U;
inline constexpr uint32_t CALENDAR_MAY_DEFER_EXCLUSIVE_URMA_ROW = 2U;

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

// Immutable graph-local records. Indices and offsets are relative to one body.
enum class CalendarWaitKind : uint32_t { COMPLETION, BARRIER_DEFER, FANIN, FUSED_FANIN, FUSED_PRODUCER };

struct CalendarGraphWait {
    CalendarWaitKind kind;
    uint32_t index;
    uint64_t target;
};

struct CalendarGraphTask {
    uint32_t bindings[3];  // UINT32_MAX for an unused role.
    uint32_t extra;
    uint32_t first_wait;
    uint32_t wait_count;
    uint32_t waits;
    uint32_t barrier_count;
    uint32_t barrier_waits;
    uint32_t slot{UINT32_MAX};  // A fused producer indexes the invocation's fan-in slots.
    uint32_t target{};
    uint32_t defer_bit{};
    int32_t timing_slot;
    uint8_t predicate;  // 0: absent, 1: local, 2: shared
    uint8_t fused;
    uint8_t may_defer;  // CALENDAR_MAY_DEFER and the exclusive URMA row flag.
    uint8_t inline_wait;
    uint16_t rows;
    uint8_t mask;
    uint8_t sync_start;
};

// Read-only tables may be shared. The binding and auxiliary output intervals
// and argument copies belong exclusively to the invocation's materializer.
struct CalendarGraphBinding {
    uint32_t tasks;
    uint32_t waits;
    uint32_t wait_count;
    uint32_t exits;
    uint32_t exit_count;
    uint32_t bindings;
    uint32_t binding_count;
    uint32_t auxiliary;
    uint32_t auxiliary_bytes;
    uint32_t fanin_base;
    uint32_t fanin_count;
    uint32_t task_count;
    uint64_t argument_base;
    uint64_t argument_bytes;
};

struct CalendarOuterPatch {
    uint32_t dispatch_offsets[3];
};

static_assert(sizeof(CalendarOuterPatch) == 12);
static_assert(std::is_trivially_copyable_v<CalendarOuterPatch> && std::is_standard_layout_v<CalendarOuterPatch>);
static_assert(std::is_trivially_copyable_v<CalendarLaneSlice> && std::is_standard_layout_v<CalendarLaneSlice>);
static_assert(std::is_trivially_copyable_v<CalendarGraphTask> && std::is_standard_layout_v<CalendarGraphTask>);
static_assert(std::is_trivially_copyable_v<CalendarGraphWait> && std::is_standard_layout_v<CalendarGraphWait>);
static_assert(sizeof(CalendarGraphBinding) == 64);
static_assert(sizeof(CalendarGraphTask) == 60);
static_assert(sizeof(CalendarGraphWait) == 16);
static_assert(sizeof(CalendarHeader) == 128);
static_assert(std::is_trivially_copyable_v<CalendarHeader> && std::is_standard_layout_v<CalendarHeader>);
static_assert(sizeof(CalendarLaneSlice) == 8);
static_assert(sizeof(CalendarSpanRecord) == 40);
static_assert(sizeof(CalendarLane) == 32);
static_assert(std::is_trivially_copyable_v<CalendarLane> && std::is_standard_layout_v<CalendarLane>);
static_assert(std::is_trivially_copyable_v<CalendarSpanRecord> && std::is_standard_layout_v<CalendarSpanRecord>);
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
