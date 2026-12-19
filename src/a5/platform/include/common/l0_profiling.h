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

constexpr uint32_t L0_CONFIG_CONTINUOUS_FIRST = 2;
constexpr uint32_t L0_CONFIG_CONTINUOUS_NEXT = 3;
constexpr uint32_t L0_CONFIG_STOP_SESSION = 4;
constexpr uint32_t L0_CONFIG_WARMUP = 5;

struct L0ConfigArgs {
    uint64_t reg_addr_table{0};
    uint64_t gm_addr_table{0};
    uint64_t snapshots{0};
    uint64_t end_snapshots{0};
    uint64_t dfx_shm{0};
    uint64_t execution_sequence{0};
    uint32_t core_count{0};
    uint32_t buffer_len{0};
    uint32_t buffer_capacity{0};
    uint32_t reuse_l0_layout{0};
};

constexpr uint32_t L0_DFX_PREFLIGHT_OK = 0;
constexpr uint32_t L0_DFX_PREFLIGHT_MISSING_ADDRESS = 1;
constexpr uint32_t L0_DFX_PREFLIGHT_KNOWN_UNAVAILABLE = 4;
// A live GM handoff has no measured start cursor.
constexpr uint32_t L0_DFX_PREFLIGHT_LIVE_HANDOFF = 5;
constexpr uint32_t L0_DFX_PREFLIGHT_LIVE_MEASURED = 6;
constexpr uint32_t L0_DFX_PREFLIGHT_LIVE_CURSOR_FAILED = 7;

struct L0CoreRegSnapshot {
    uint64_t requested_base{0};
    uint64_t observed_base{0};
    uint32_t observed_len{0};
    uint32_t observed_global_en{0};
    uint32_t observed_en{0};
    uint32_t initial_wptr{0};
    uint32_t initial_samp_wrt{0};
    uint32_t preflight_status{L0_DFX_PREFLIGHT_OK};
    uint32_t initial_samp_wrt_after{0};
};

inline bool l0_slot_unavailable(const L0CoreRegSnapshot &snapshot) {
    if (snapshot.preflight_status == L0_DFX_PREFLIGHT_KNOWN_UNAVAILABLE) return true;
    if (snapshot.preflight_status >= L0_DFX_PREFLIGHT_LIVE_HANDOFF) return false;
    // Identify non-writable slots from configuration readback alone. Cursor
    // registers are only sampled after a physical worker has reported in.
    const bool all_ones = snapshot.observed_base == UINT64_MAX && snapshot.observed_len == UINT32_MAX &&
                          snapshot.observed_global_en == UINT32_MAX;
    const bool unwritable_zero = snapshot.requested_base != 0 && snapshot.observed_base == 0 &&
                                 snapshot.observed_len == 0 && snapshot.observed_global_en == 0 &&
                                 snapshot.observed_en == 0;
    return all_ones || unwritable_zero;
}

constexpr uint32_t L0_DFX_STATUS_SKIPPED = 0;
constexpr uint32_t L0_DFX_STATUS_STAGED = 1;
constexpr uint32_t L0_DFX_STATUS_UNAVAILABLE = 2;
constexpr uint32_t L0_DFX_STATUS_UNTRUSTWORTHY = 3;
constexpr uint32_t L0_DFX_CORE_TYPE_UNKNOWN = 0;
constexpr uint32_t L0_DFX_CORE_TYPE_AIC = 1;
constexpr uint32_t L0_DFX_CORE_TYPE_AIV = 2;

struct L0CoreEndSnapshot {
    uint64_t observed_base{0};
    uint32_t wptr{0};
    uint32_t samp_wrt{0};
    uint32_t en{0};
    uint32_t global_en{0};
    uint32_t buffer_len{0};
    uint32_t reserved{0};
    uint32_t samp_wrt_before{0};
};

static_assert(std::is_trivially_copyable_v<L0ConfigArgs> && std::is_standard_layout_v<L0ConfigArgs>);
static_assert(std::is_trivially_copyable_v<L0CoreRegSnapshot> && std::is_standard_layout_v<L0CoreRegSnapshot>);
static_assert(std::is_trivially_copyable_v<L0CoreEndSnapshot> && std::is_standard_layout_v<L0CoreEndSnapshot>);
static_assert(sizeof(L0ConfigArgs) == 64 && sizeof(L0CoreRegSnapshot) == 48);
static_assert(sizeof(L0CoreEndSnapshot) == 40);

constexpr uint32_t L0_DFX_TAIL_HEADROOM_BYTES = 64u << 10;

// BIU records use tags 0..6, E and F, plus the DDDDDDDD padding word.
constexpr uint32_t L0_DFX_READBACK_GUARD = 0xD0000000u;

inline uint32_t l0_readback_guard_offset(uint32_t start, uint32_t len) {
    // Use a word behind the first task cursor, before even the earliest
    // valid wrap. At offset zero the preceding word is in the previous lap.
    if (len <= L0_DFX_TAIL_HEADROOM_BYTES || (start | len) % sizeof(uint32_t) != 0) return UINT32_MAX;
    const uint32_t wrap_floor = len - L0_DFX_TAIL_HEADROOM_BYTES;
    return std::min(start == 0 ? wrap_floor : start, wrap_floor) - sizeof(uint32_t);
}

// The sampler byte count brackets the separate write-pointer read.
struct L0Cursor {
    uint32_t wptr;
    uint32_t before;
    uint32_t after;
};

static_assert(std::is_trivially_copyable_v<L0Cursor> && std::is_standard_layout_v<L0Cursor>);
static_assert(sizeof(L0Cursor) == 12);

inline L0Cursor l0_cursor(const L0CoreRegSnapshot &start) {
    return {start.initial_wptr, start.initial_samp_wrt, start.initial_samp_wrt_after};
}

inline L0Cursor l0_cursor(const L0CoreEndSnapshot &end) { return {end.wptr, end.samp_wrt_before, end.samp_wrt}; }

struct alignas(64) L0BufferState {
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
    L0Cursor begin;
    L0Cursor end;
};

constexpr uint32_t L0_DFX_CAPTURE_OK = 0;
constexpr uint32_t L0_DFX_CAPTURE_RANGE_ERROR = 2;
constexpr uint32_t L0_DFX_CAPTURE_READBACK_UNVERIFIED = 3;
constexpr uint32_t L0_DFX_CAPTURE_HOST_IO_ERROR = 4;

struct alignas(64) L0DataHeader {
    L0ConfigArgs config;
};
static_assert(sizeof(L0DataHeader) == 64);

constexpr uint32_t L0_EXECUTION_SLOT_COUNT = 2;

struct L0ExecutionSlotCredit {
    alignas(64) volatile uint64_t host_release_sequence;
    alignas(64) volatile uint64_t device_lease_sequence;
};

struct L0ExecutionControl {
    alignas(64) uint32_t slot_count;
    uint32_t continuous;
    L0ConfigArgs configs[L0_EXECUTION_SLOT_COUNT];
    uint32_t incremental_copy;
    L0ExecutionSlotCredit credits[L0_EXECUTION_SLOT_COUNT];
    alignas(64) uint32_t stop_ack;
};

static_assert(sizeof(L0ExecutionSlotCredit) == 128);
static_assert(offsetof(L0ExecutionSlotCredit, device_lease_sequence) == 64);
static_assert(std::is_trivially_copyable_v<L0ExecutionControl> && std::is_standard_layout_v<L0ExecutionControl>);
static_assert(sizeof(L0ExecutionControl) == 512 && alignof(L0ExecutionControl) == 64);
static_assert(offsetof(L0ExecutionControl, configs) == 8);
static_assert(offsetof(L0ExecutionControl, incremental_copy) == 136);
static_assert(offsetof(L0ExecutionControl, credits) == 192);
static_assert(offsetof(L0ExecutionControl, stop_ack) == 448);

inline size_t l0_dfx_data_size(uint32_t num_cores) {
    return sizeof(L0DataHeader) + static_cast<size_t>(num_cores) * sizeof(L0BufferState);
}

inline L0BufferState *l0_dfx_state(void *base, uint32_t core_index) {
    return reinterpret_cast<L0BufferState *>(static_cast<uint8_t *>(base) + sizeof(L0DataHeader)) + core_index;
}

static_assert(std::is_standard_layout_v<L0BufferState> && std::is_trivially_copyable_v<L0BufferState>);
static_assert(sizeof(L0BufferState) == 64);
static_assert(std::is_standard_layout_v<L0DataHeader> && std::is_trivially_copyable_v<L0DataHeader>);

// Ring range calculation shared by AICPU and Host.

struct L0RingRange {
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

// samp_wrt counts written bytes, while a variable-size timestamp record may
// force WPTR to wrap before reaching ring_len or extend into the allocated
// guard after it. For one wrap, the written tail ends at initial_wptr +
// produced - end_wptr. The GM allocation, not the programmed ring length,
// bounds that final record. Multiple wraps cannot be reconstructed from two
// snapshots and must be rejected by the caller's occupancy check.
inline L0RingRange l0_plan_ring_range(
    uint32_t initial_wptr, uint32_t initial_samp_wrt, uint32_t end_samp_wrt, uint32_t end_wptr, uint32_t ring_len,
    uint32_t ring_capacity
) {
    L0RingRange result{};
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
    if (result.tail_unused_bytes > L0_DFX_TAIL_HEADROOM_BYTES) {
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

inline L0RingRange l0_plan_ring_range(
    uint32_t initial_wptr, uint32_t initial_samp_wrt, uint32_t end_samp_wrt, uint32_t end_wptr, uint32_t ring_len
) {
    return l0_plan_ring_range(initial_wptr, initial_samp_wrt, end_samp_wrt, end_wptr, ring_len, ring_len);
}

// On A5 the observed GM wrap point includes one extra 32-byte write.
// SAMP_WRT can include samples that never reached GM. Only WPTR locates
// the bytes to copy. Callers must separately rule out an overwritten ring.
constexpr uint32_t L0_DFX_WRAP_EXTRA_BYTES = 32;

inline L0RingRange l0_gm_ring_range(uint32_t begin, uint32_t end, uint32_t len, uint32_t capacity) {
    L0RingRange range{};
    const uint64_t wrap = static_cast<uint64_t>(len) + L0_DFX_WRAP_EXTRA_BYTES;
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

inline bool l0_copy_due(const L0RingRange &range, uint32_t len) {
    return range.trustworthy() && range.bytes != 0 && (range.wrapped || range.bytes >= len / 8);
}

// Applies to retired state or on the sole checkpoint producer for this core.
inline L0Cursor l0_committed_cursor(const L0BufferState &state, const L0CoreRegSnapshot &start) {
    if (state.accepted == 0) return l0_cursor(start);
    return state.accepted == state.offered ? state.end : state.begin;
}

// Called after all AICores have acknowledged retirement.
extern "C" void simpler_aicpu_l0_snapshot();

int configure_l0_capture(const L0ConfigArgs &config);
int bind_core_swimlane_execution(uint64_t control_addr);

// Called once for each physical worker after its handshake, before task dispatch.
void l0_live_capture_task_start(uint32_t physical_core_id);

// Each physical core has one checkpoint producer between task start and retirement.
void l0_live_capture_checkpoint(uint32_t physical_core_id);

extern "C" bool is_l0_swimlane_enabled();
bool is_l0_incremental_copy_enabled();

uint64_t get_sys_cnt_aicpu();

// At the ~246 kB/ms per AIV measured on TMR Paged Attention (filter 0), a 1 ms
// delay past the 1/8 trigger leaves about 64% of the smallest 1 MiB ring free.
constexpr uint64_t L0_CHECKPOINT_INTERVAL_CYCLES = PLATFORM_PROF_SYS_CNT_FREQ / 1000;  // 1 ms

class L0CheckpointTimer {
public:
    bool due() {
        if (!enabled_) return false;
        const uint64_t now = get_sys_cnt_aicpu();
        if (now - last_ < L0_CHECKPOINT_INTERVAL_CYCLES) return false;
        last_ = now;
        return true;
    }

private:
    const bool enabled_{is_l0_incremental_copy_enabled()};
    uint64_t last_{0};
};

// Publish the physical ID and type retained by handshake before taking the terminal snapshot.
void l0_live_capture_note_core_type(uint32_t physical_core_id, bool is_aic);
