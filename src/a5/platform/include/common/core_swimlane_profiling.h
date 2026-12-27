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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "common/platform_config.h"

constexpr uint32_t CORE_SWIMLANE_CONFIG_INITIAL = 0;
constexpr uint32_t CORE_SWIMLANE_CONFIG_REUSE_LAYOUT = 1;
constexpr uint32_t CORE_SWIMLANE_CONFIG_CONTINUOUS_FIRST = 2;
constexpr uint32_t CORE_SWIMLANE_CONFIG_CONTINUOUS_NEXT = 3;
constexpr uint32_t CORE_SWIMLANE_CONFIG_STOP_SESSION = 4;
constexpr uint32_t CORE_SWIMLANE_CONFIG_WARMUP = 5;

struct CoreSwimlaneConfigArgs {
    uint64_t reg_addr_table{0};
    uint64_t gm_addr_table{0};
    uint64_t snapshots{0};
    uint64_t end_snapshots{0};
    uint64_t dfx_shm{0};
    uint64_t execution_sequence{0};
    uint32_t core_count{0};
    uint32_t buffer_len{0};
    uint32_t buffer_capacity{0};
    uint32_t mode{CORE_SWIMLANE_CONFIG_INITIAL};
};

constexpr uint32_t CORE_SWIMLANE_PREFLIGHT_OK = 0;
constexpr uint32_t CORE_SWIMLANE_PREFLIGHT_MISSING_ADDRESS = 1;
constexpr uint32_t CORE_SWIMLANE_PREFLIGHT_KNOWN_UNAVAILABLE = 4;
// A live GM handoff has no measured start cursor.
constexpr uint32_t CORE_SWIMLANE_PREFLIGHT_LIVE_HANDOFF = 5;
constexpr uint32_t CORE_SWIMLANE_PREFLIGHT_LIVE_MEASURED = 6;
constexpr uint32_t CORE_SWIMLANE_PREFLIGHT_LIVE_CURSOR_FAILED = 7;

struct CoreSwimlaneStartSnapshot {
    uint64_t requested_base{0};
    uint64_t observed_base{0};
    uint32_t observed_len{0};
    uint32_t observed_global_en{0};
    uint32_t observed_en{0};
    uint32_t initial_wptr{0};
    uint32_t initial_samp_wrt{0};
    uint32_t preflight_status{CORE_SWIMLANE_PREFLIGHT_OK};
    uint32_t initial_samp_wrt_after{0};
};

inline bool core_swimlane_slot_unavailable(const CoreSwimlaneStartSnapshot &snapshot) {
    if (snapshot.preflight_status == CORE_SWIMLANE_PREFLIGHT_KNOWN_UNAVAILABLE) return true;
    if (snapshot.preflight_status >= CORE_SWIMLANE_PREFLIGHT_LIVE_HANDOFF) return false;
    // Identify non-writable slots from configuration readback alone. Cursor
    // registers are only sampled after a physical worker has reported in.
    const bool all_ones = snapshot.observed_base == UINT64_MAX && snapshot.observed_len == UINT32_MAX &&
                          snapshot.observed_global_en == UINT32_MAX;
    const bool unwritable_zero = snapshot.requested_base != 0 && snapshot.observed_base == 0 &&
                                 snapshot.observed_len == 0 && snapshot.observed_global_en == 0 &&
                                 snapshot.observed_en == 0;
    return all_ones || unwritable_zero;
}

constexpr uint32_t CORE_SWIMLANE_STATUS_SKIPPED = 0;
constexpr uint32_t CORE_SWIMLANE_STATUS_STAGED = 1;
constexpr uint32_t CORE_SWIMLANE_STATUS_UNAVAILABLE = 2;
constexpr uint32_t CORE_SWIMLANE_STATUS_UNTRUSTWORTHY = 3;
constexpr uint32_t CORE_SWIMLANE_CORE_TYPE_UNKNOWN = 0;
constexpr uint32_t CORE_SWIMLANE_CORE_TYPE_AIC = 1;
constexpr uint32_t CORE_SWIMLANE_CORE_TYPE_AIV = 2;

struct CoreSwimlaneEndSnapshot {
    uint64_t observed_base{0};
    uint32_t wptr{0};
    uint32_t samp_wrt{0};
    uint32_t en{0};
    uint32_t global_en{0};
    uint32_t buffer_len{0};
    uint32_t reserved{0};
    uint32_t samp_wrt_before{0};
};

static_assert(
    std::is_trivially_copyable_v<CoreSwimlaneConfigArgs> && std::is_standard_layout_v<CoreSwimlaneConfigArgs>
);
static_assert(
    std::is_trivially_copyable_v<CoreSwimlaneStartSnapshot> && std::is_standard_layout_v<CoreSwimlaneStartSnapshot>
);
static_assert(
    std::is_trivially_copyable_v<CoreSwimlaneEndSnapshot> && std::is_standard_layout_v<CoreSwimlaneEndSnapshot>
);
static_assert(sizeof(CoreSwimlaneConfigArgs) == 64 && sizeof(CoreSwimlaneStartSnapshot) == 48);
static_assert(sizeof(CoreSwimlaneEndSnapshot) == 40);

constexpr uint32_t CORE_SWIMLANE_TAIL_HEADROOM_BYTES = 64u << 10;

// BIU records use tags 0..6, E and F, plus the DDDDDDDD padding word.
constexpr uint32_t CORE_SWIMLANE_READBACK_GUARD = 0xD0000000u;

inline uint32_t core_swimlane_readback_guard_offset(uint32_t start, uint32_t len) {
    // Use a word behind the first task cursor, before even the earliest
    // valid wrap. At offset zero the preceding word is in the previous lap.
    if (len <= CORE_SWIMLANE_TAIL_HEADROOM_BYTES || (start | len) % sizeof(uint32_t) != 0) return UINT32_MAX;
    const uint32_t wrap_floor = len - CORE_SWIMLANE_TAIL_HEADROOM_BYTES;
    return std::min(start == 0 ? wrap_floor : start, wrap_floor) - sizeof(uint32_t);
}

// The sampler byte count brackets the separate write-pointer read.
struct CoreSwimlaneCursor {
    uint32_t wptr;
    uint32_t before;
    uint32_t after;
};

static_assert(std::is_trivially_copyable_v<CoreSwimlaneCursor> && std::is_standard_layout_v<CoreSwimlaneCursor>);
static_assert(sizeof(CoreSwimlaneCursor) == 12);

inline CoreSwimlaneCursor core_swimlane_cursor(const CoreSwimlaneStartSnapshot &start) {
    return {start.initial_wptr, start.initial_samp_wrt, start.initial_samp_wrt_after};
}

inline CoreSwimlaneCursor core_swimlane_cursor(const CoreSwimlaneEndSnapshot &end) {
    return {end.wptr, end.samp_wrt_before, end.samp_wrt};
}

struct alignas(64) CoreSwimlaneBufferState {
    uint32_t physical_core_id;
    uint32_t capture_error;
    volatile uint32_t producer_stopped;
    volatile uint32_t core_type;
    volatile uint32_t run_retired;
    // AICPU publishes begin/end before offered and keeps them stable until Host
    // acknowledges the copy. accepted names the prefix with a relocated guard.
    volatile uint32_t offered;
    volatile uint32_t acknowledged;
    volatile uint32_t accepted;
    CoreSwimlaneCursor begin;
    CoreSwimlaneCursor end;
    // Keep the existing slot layout. Zero means unbound, including zeroed legacy padding.
    volatile uint32_t worker_id_plus_one;
    volatile uint32_t task_marks;  // Task boundary MARKs are enabled for this worker.
};

constexpr uint32_t CORE_SWIMLANE_CAPTURE_OK = 0;
constexpr uint32_t CORE_SWIMLANE_CAPTURE_RANGE_ERROR = 2;
constexpr uint32_t CORE_SWIMLANE_CAPTURE_READBACK_UNVERIFIED = 3;
constexpr uint32_t CORE_SWIMLANE_CAPTURE_HOST_IO_ERROR = 4;

struct alignas(64) CoreSwimlaneDataHeader {
    CoreSwimlaneConfigArgs config;
};
static_assert(sizeof(CoreSwimlaneDataHeader) == 64);

constexpr uint32_t CORE_SWIMLANE_EXECUTION_SLOT_COUNT = 2;

struct CoreSwimlaneExecutionSlotCredit {
    alignas(64) volatile uint64_t host_release_sequence;
    alignas(64) volatile uint64_t device_lease_sequence;
};
static_assert(
    std::is_trivially_copyable_v<CoreSwimlaneExecutionSlotCredit> &&
    std::is_standard_layout_v<CoreSwimlaneExecutionSlotCredit>
);

struct CoreSwimlaneExecutionControl {
    alignas(64) uint32_t slot_count;
    uint32_t continuous;
    CoreSwimlaneConfigArgs configs[CORE_SWIMLANE_EXECUTION_SLOT_COUNT];
    uint32_t incremental_copy;
    CoreSwimlaneExecutionSlotCredit credits[CORE_SWIMLANE_EXECUTION_SLOT_COUNT];
    alignas(64) uint32_t stop_ack;
};

static_assert(sizeof(CoreSwimlaneExecutionSlotCredit) == 128);
static_assert(offsetof(CoreSwimlaneExecutionSlotCredit, device_lease_sequence) == 64);
static_assert(
    std::is_trivially_copyable_v<CoreSwimlaneExecutionControl> &&
    std::is_standard_layout_v<CoreSwimlaneExecutionControl>
);
static_assert(sizeof(CoreSwimlaneExecutionControl) == 512 && alignof(CoreSwimlaneExecutionControl) == 64);
static_assert(offsetof(CoreSwimlaneExecutionControl, configs) == 8);
static_assert(offsetof(CoreSwimlaneExecutionControl, incremental_copy) == 136);
static_assert(offsetof(CoreSwimlaneExecutionControl, credits) == 192);
static_assert(offsetof(CoreSwimlaneExecutionControl, stop_ack) == 448);

inline size_t core_swimlane_data_size(uint32_t num_cores) {
    return sizeof(CoreSwimlaneDataHeader) + static_cast<size_t>(num_cores) * sizeof(CoreSwimlaneBufferState);
}

inline CoreSwimlaneBufferState *core_swimlane_buffer_state(void *base, uint32_t core_index) {
    return reinterpret_cast<CoreSwimlaneBufferState *>(static_cast<uint8_t *>(base) + sizeof(CoreSwimlaneDataHeader)) +
           core_index;
}

static_assert(
    std::is_standard_layout_v<CoreSwimlaneBufferState> && std::is_trivially_copyable_v<CoreSwimlaneBufferState>
);
static_assert(sizeof(CoreSwimlaneBufferState) == 64);
static_assert(
    std::is_standard_layout_v<CoreSwimlaneDataHeader> && std::is_trivially_copyable_v<CoreSwimlaneDataHeader>
);

// Ring range calculation shared by AICPU and Host.

struct CoreSwimlaneRingRange {
    uint32_t start{0};
    uint32_t bytes{0};
    uint32_t first_bytes{0};
    uint32_t second_bytes{0};
    uint32_t lost_bytes{0};
    uint32_t tail_unused_bytes{0};
    bool wrapped{false};
    bool counter_wrapped{false};
    bool invalid_pointer{false};
    bool pointer_mismatch{false};
    bool possible_overrun{false};

    bool contains(uint32_t offset) const {
        return (offset >= start && offset - start < first_bytes) || offset < second_bytes;
    }

    bool trustworthy() const {
        return !counter_wrapped && !invalid_pointer && !pointer_mismatch && !possible_overrun && lost_bytes == 0;
    }
};

// Terminal snapshots without a measured live cursor assume every generated
// byte reached GM. For one wrap, initial_wptr + produced - end_wptr locates
// the tail of the last record, which may stop short of ring_len or extend
// into the guard. Two snapshots cannot reconstruct multiple wraps.
inline CoreSwimlaneRingRange core_swimlane_plan_ring_range(
    uint32_t initial_wptr, uint32_t initial_samp_wrt, uint32_t end_samp_wrt, uint32_t end_wptr, uint32_t ring_len,
    uint32_t ring_capacity
) {
    CoreSwimlaneRingRange result{};
    if (ring_len == 0 || ring_capacity < ring_len || initial_wptr > ring_capacity || end_wptr > ring_capacity) {
        result.invalid_pointer = true;
        return result;
    }
    result.counter_wrapped = end_samp_wrt < initial_samp_wrt;
    const uint32_t produced = end_samp_wrt - initial_samp_wrt;
    result.possible_overrun = produced > ring_len;
    const uint64_t linear_end = static_cast<uint64_t>(initial_wptr) + produced;
    if (linear_end == end_wptr) {
        result.start = initial_wptr;
        result.bytes = produced;
        result.first_bytes = produced;
        return result;
    }
    if (linear_end < end_wptr) {
        result.pointer_mismatch = true;
        return result;
    }
    const uint64_t wrap_end = linear_end - end_wptr;
    if (wrap_end < initial_wptr || wrap_end > ring_capacity) {
        result.pointer_mismatch = true;
        return result;
    }
    result.tail_unused_bytes = wrap_end < ring_len ? ring_len - static_cast<uint32_t>(wrap_end) : 0;
    if (result.tail_unused_bytes > CORE_SWIMLANE_TAIL_HEADROOM_BYTES) {
        result.pointer_mismatch = true;
        return result;
    }
    result.wrapped = true;
    result.start = std::max(initial_wptr, end_wptr);
    result.first_bytes = result.start < wrap_end ? static_cast<uint32_t>(wrap_end - result.start) : 0;
    result.second_bytes = end_wptr;
    result.bytes = result.first_bytes + result.second_bytes;
    result.lost_bytes = produced - result.bytes;
    return result;
}

inline CoreSwimlaneRingRange core_swimlane_plan_ring_range(
    uint32_t initial_wptr, uint32_t initial_samp_wrt, uint32_t end_samp_wrt, uint32_t end_wptr, uint32_t ring_len
) {
    return core_swimlane_plan_ring_range(initial_wptr, initial_samp_wrt, end_samp_wrt, end_wptr, ring_len, ring_len);
}

// On A5 the observed GM wrap point includes one extra 32-byte write.
constexpr uint32_t CORE_SWIMLANE_WRAP_EXTRA_BYTES = 32;

// WPTR delimits the bytes in GM. SAMP_WRT bounds generated bytes, including
// samples lost before the write. Callers check for overwrites separately.
inline CoreSwimlaneRingRange
core_swimlane_gm_ring_range(uint32_t begin, uint32_t end, uint32_t len, uint32_t capacity) {
    CoreSwimlaneRingRange range{};
    const uint64_t wrap = static_cast<uint64_t>(len) + CORE_SWIMLANE_WRAP_EXTRA_BYTES;
    if (!len || capacity < len || begin > capacity || end > capacity || begin > wrap || end > wrap ||
        ((begin | end) % sizeof(uint32_t)) != 0 || (end < begin && wrap > capacity)) {
        range.invalid_pointer = true;
        return range;
    }
    range.start = begin;
    range.wrapped = end < begin;
    range.first_bytes = range.wrapped ? static_cast<uint32_t>(wrap - begin) : end - begin;
    range.second_bytes = range.wrapped ? end : 0;
    range.bytes = range.first_bytes + range.second_bytes;
    range.possible_overrun = range.bytes > len;
    return range;
}

inline bool core_swimlane_copy_due(const CoreSwimlaneRingRange &range, uint32_t len) {
    return range.trustworthy() && range.bytes != 0 && (range.wrapped || range.bytes >= len / 8);
}

// Applies to retired state or on the sole checkpoint producer for this core.
inline CoreSwimlaneCursor
core_swimlane_committed_cursor(const CoreSwimlaneBufferState &state, const CoreSwimlaneStartSnapshot &start) {
    if (state.accepted == 0) return core_swimlane_cursor(start);
    return state.accepted == state.offered ? state.end : state.begin;
}

// Called after all AICores have acknowledged retirement.
extern "C" void simpler_aicpu_core_swimlane_snapshot();

int configure_core_swimlane_capture(const CoreSwimlaneConfigArgs &config);
int bind_core_swimlane_execution(uint64_t control_addr);

// Called once for each physical worker after its handshake, before task dispatch.
void core_swimlane_task_start(uint32_t physical_core_id);

// Each physical core has one checkpoint producer between task start and retirement.
void checkpoint_core_swimlane_capture(uint32_t physical_core_id);

extern "C" bool is_core_swimlane_enabled();
bool is_core_swimlane_incremental_copy_enabled();

uint64_t get_sys_cnt_aicpu();

constexpr uint64_t CORE_SWIMLANE_CHECKPOINT_INTERVAL_CYCLES = PLATFORM_PROF_SYS_CNT_FREQ / 1000;  // 1 ms

class CoreSwimlaneCheckpointTimer {
public:
    bool due() {
        if (!enabled_) return false;
        const uint64_t now = get_sys_cnt_aicpu();
        if (now - last_ < CORE_SWIMLANE_CHECKPOINT_INTERVAL_CYCLES) return false;
        last_ = now;
        return true;
    }

private:
    const bool enabled_{is_core_swimlane_incremental_copy_enabled()};
    uint64_t last_{0};
};

// Bind the effective flags of each hardware launch, including launches with no profiling.
void core_swimlane_bind_launch_flags(uint32_t flags);

// Bind the current execution's Chip worker to the physical L0 slot before the terminal snapshot.
void core_swimlane_note_worker(uint32_t physical_core_id, uint32_t worker_id, bool is_aic);

// WSE shares the launch structures above without the A5 Core Swimlane flag.
#if defined(SIMPLER_DFX_FLAG_CORE_SWIMLANE)
namespace simpler::dfx {

// L0 MARKs have no source tag. During Core Swimlane capture, PIPE_S reserves
// [TASK_MARK_BASE, TASK_MARK_BASE + TASK_MARK_MASK] for boundaries and TASK_MARK_TAIL for padding.
// A user MARK with the same pipe and ID can silently replace a lost boundary.
inline constexpr uint16_t TASK_MARK_BASE = 0x800;
inline constexpr uint16_t TASK_MARK_MASK = 0x3ff;
inline constexpr uint16_t TASK_MARK_TAIL = 0xf00;

#if defined(__CCE_AICORE__)
__aicore__
#endif
    inline constexpr bool core_task_marks_enabled(uint32_t flags) {
    return SIMPLER_GET_DFX_FLAG(flags, SIMPLER_DFX_FLAG_CORE_SWIMLANE);
}

#if defined(__CCE_AICORE__)
__aicore__
#endif
    inline constexpr uint16_t task_mark_id(uint32_t dispatch_id) {
    return static_cast<uint16_t>(TASK_MARK_BASE | (dispatch_id & TASK_MARK_MASK));
}

#if defined(__CCE_AICORE__)
__aicore__ __attribute__((always_inline)) inline void mark_task_boundary(uint32_t dispatch_id) {
    bisheng::cce::mark_stamp<PIPE_S>(task_mark_id(dispatch_id));
}

__aicore__ __attribute__((always_inline)) inline void flush_task_marks() {
    // Push the last boundary into a full 32-byte sample block before retirement.
#pragma unroll
    for (int i = 0; i < 8; ++i)
        bisheng::cce::mark_stamp<PIPE_S>(TASK_MARK_TAIL);
}
#else
// The simulator has no L0 sampler.
inline void mark_task_boundary(uint32_t) {}
inline void flush_task_marks() {}
#endif

}  // namespace simpler::dfx
#endif
