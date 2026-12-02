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
#include <array>
#include <cstdint>
#include <cstring>

#include "scheduler/calendar_wire.h"
#include "urma_watchdog_snapshot.h"

namespace simpler::percounter {
namespace calendar_watchdog_detail {

inline constexpr uint32_t COUNTER_LIMIT = 512;
inline constexpr uint32_t SLOT_LIMIT = 512;
inline constexpr uint32_t RANGE_LIMIT = 128;
inline constexpr uint32_t ROW_LIMIT = 4096;
inline constexpr uint16_t WAIT_LIMIT = 8;
inline constexpr uint32_t BINDING_LIMIT = 64;

struct CalendarImage {
    uint64_t base;
    uint64_t bytes;

    template <typename T>
    const T *table(uint64_t offset, uint64_t count = 1) const {
        if (offset < sizeof(CalendarRangeHeader)) return nullptr;
        return urma_watchdog_region<T>(base, bytes, offset, count);
    }

    const CalendarDispatch *dispatch(const CalendarRange &range, const CalendarExecutionRow &row) const {
        return table<CalendarDispatch>(uint64_t{range.binding_offset} + row.dispatch_offset);
    }

    const CalendarExecutionExtra *extra(const CalendarRange &range, const CalendarDispatch &dispatch) const {
        // The Host allocates the dispatch table before any of the execution extras.
        if (dispatch.extra_offset < sizeof(CalendarDispatch)) return nullptr;
        return table<CalendarExecutionExtra>(uint64_t{range.binding_offset} + dispatch.extra_offset);
    }
};

struct NotifySlots {
    const uint64_t *begin;
    const uint64_t *end;

    bool contains(uint64_t address) const {
        // The Host binds this table to A5 SoC SET/read slots, which are 32-byte aligned.
        return urma_watchdog_address(address, sizeof(uint32_t), 32) && std::find(begin, end, address) != end;
    }
};

template <typename ReadSlot>
bool find_incomplete_counter(
    const PercounterControl &control, const PercounterCounter *counters, NotifySlots slots, ReadSlot &read_slot,
    CalendarWatchdogState &state
) {
    const uint32_t limit = static_cast<uint32_t>(std::min<uint64_t>(control.table_task_count, COUNTER_LIMIT));
    uint64_t previous_address = 0;
    uint32_t previous_word = 0;
    for (uint32_t task = 0; task < limit; ++task) {
        ++state.counters_examined;
        const auto &counter = counters[task];
        const uint64_t address = counter.completion_notify_address;
        const uint32_t target = counter.completion_notify_target;
        if (address == 0 && target == 0) continue;
        if (target == 0 || target > CALENDAR_COUNT_MASK || !urma_watchdog_address(address, sizeof(uint32_t), 32)) {
            state.flags |= CALENDAR_WATCHDOG_INVALID;
            continue;
        }
        if (!slots.contains(address)) {
            if ((state.flags & CALENDAR_WATCHDOG_SLOTS_CAPPED) == 0) state.flags |= CALENDAR_WATCHDOG_INVALID;
            continue;
        }
        if (previous_address != address) {
            previous_word = read_slot(address);
            previous_address = address;
        }
        const uint32_t observed = previous_word & CALENDAR_COUNT_MASK;
        if (observed >= target) continue;

        state.flags |= CALENDAR_WATCHDOG_TASK;
        state.task = task;
        state.observed = observed;
        state.target = target;
        return true;
    }
    if (control.table_task_count > limit) state.flags |= CALENDAR_WATCHDOG_COUNTERS_CAPPED;
    return false;
}

template <typename ReadSlot>
void sample_waits(
    CalendarImage image, const CalendarRange &range, const CalendarExecutionRow &row, const CalendarDispatch &dispatch,
    NotifySlots slots, ReadSlot &read_slot, CalendarWatchdogState &state
) {
    if (row.wait_count == 0) return;
    const auto *waits =
        dispatch.waits_offset >= sizeof(CalendarDispatch) ?
            image.table<CalendarWait>(uint64_t{range.binding_offset} + dispatch.waits_offset, row.wait_count) :
            nullptr;
    if (waits == nullptr) {
        state.flags |= CALENDAR_WATCHDOG_INVALID | CALENDAR_WATCHDOG_WAIT_UNOBSERVED;
        return;
    }
    const uint16_t limit = std::min(row.wait_count, WAIT_LIMIT);
    if (limit < row.wait_count) state.flags |= CALENDAR_WATCHDOG_WAIT_UNOBSERVED;
    for (uint16_t i = 0; i < limit; ++i) {
        const auto &wait = waits[i];
        const uint64_t tag = wait.read_cmd & CALENDAR_WAIT_TAG_MASK;
        if (tag != CALENDAR_WAIT_NOTIFY && tag != CALENDAR_WAIT_DEFER) {
            state.flags |= CALENDAR_WATCHDOG_WAIT_UNOBSERVED;
            continue;
        }
        const uint64_t address = wait.read_cmd & ~CALENDAR_WAIT_TAG_MASK;
        const uint32_t target = static_cast<uint32_t>(wait.target) & CALENDAR_COUNT_MASK;
        const uint32_t defer_bit = (static_cast<uint32_t>(wait.target) >> 24) & 0xff;
        if (target == 0 || !slots.contains(address) || (tag == CALENDAR_WAIT_NOTIFY && wait.target != target) ||
            (tag == CALENDAR_WAIT_DEFER && (defer_bit < 24 || defer_bit >= 32))) {
            state.flags |= CALENDAR_WATCHDOG_WAIT_UNOBSERVED;
            continue;
        }
        const uint32_t observed = read_slot(address) & CALENDAR_COUNT_MASK;
        if (observed >= target) continue;
        state.flags |= CALENDAR_WATCHDOG_WAIT;
        state.wait_task = tag == CALENDAR_WAIT_DEFER ? static_cast<uint32_t>(wait.target >> 32) : UINT32_MAX;
        state.wait_observed = observed;
        state.wait_target = target;
        return;
    }
}

inline bool sample_collective(
    CalendarImage image, const CalendarRange &range, const CalendarExecutionRow *rows, uint32_t row,
    CalendarWatchdogState &state
) {
    if (range.progress_offset == 0) return false;
    const auto *progress = image.table<CalendarRowProgress>(range.progress_offset, range.row_count);
    if (progress == nullptr) {
        state.flags |= CALENDAR_WATCHDOG_INVALID;
        return false;
    }
    // Only the Host-initialized offset is shared. The rest of this row's progress belongs to its AIV.
    const uint32_t offset = progress[row].collective_offset;
    if (offset == 0) return false;

    const auto *collective = image.table<CalendarCollective>(offset);
    const auto *lock = image.table<uint64_t>(range.collective_lock_offset);
    const auto *dispatch = image.dispatch(range, rows[row]);
    const auto *extra = dispatch == nullptr ? nullptr : image.extra(range, *dispatch);
    if (collective == nullptr || lock == nullptr || extra == nullptr || collective->member_count == 0 ||
        collective->member_count > PLATFORM_MAX_CORES) {
        state.flags |= CALENDAR_WATCHDOG_INVALID;
        return false;
    }
    const auto *members = image.table<CalendarCollectiveMember>(collective->members_offset, collective->member_count);
    if (members == nullptr) {
        state.flags |= CALENDAR_WATCHDOG_INVALID;
        return false;
    }
    uint32_t empty = 0, other = 0, reserved = 0, granted = 0, arrived = 0, released = 0;
    uint32_t unarrived_choice = 0, unarrived_row = 0;
    bool includes_row = false;
    for (uint32_t i = 0; i < collective->member_count; ++i) {
        const auto &member = members[i];
        const auto *choice = image.table<uint64_t>(member.choice_offset);
        if (choice == nullptr || member.row == 0 || member.choice_offset == range.collective_lock_offset) {
            state.flags |= CALENDAR_WATCHDOG_INVALID;
            return false;
        }
        includes_row |= member.choice_offset == range.collective_choice_offset && member.row == row + 1;
        const uint64_t value = urma_watchdog_load(*choice);
        if (value == 0) {
            ++empty;
        } else if (value == calendar_collective_choice(member.row, CalendarChoiceStage::Arrived)) {
            ++arrived;
        } else if (value == calendar_collective_choice(member.row, CalendarChoiceStage::Released)) {
            ++released;
        } else if (value == calendar_collective_choice(member.row, CalendarChoiceStage::Reserved) ||
                   value == calendar_collective_choice(member.row, CalendarChoiceStage::Granted)) {
            if (value == calendar_collective_choice(member.row, CalendarChoiceStage::Reserved)) ++reserved;
            else ++granted;
            if (unarrived_choice == 0) {
                unarrived_choice = member.choice_offset;
                unarrived_row = member.row - 1;
            }
        } else {
            ++other;
        }
    }
    if (!includes_row) {
        state.flags |= CALENDAR_WATCHDOG_INVALID;
        return false;
    }
    state.flags |= CALENDAR_WATCHDOG_COLLECTIVE;
    state.collective_task = extra->task_id;
    state.collective_row = row;
    state.inputs_remaining = urma_watchdog_load(collective->inputs_remaining);
    state.collective_stage = urma_watchdog_load(collective->stage);
    state.phase_lock = urma_watchdog_load(*lock);
    state.choices_empty = empty;
    state.choices_this = reserved + granted + arrived + released;
    state.choices_other = other;
    state.choices_reserved = reserved;
    state.choices_granted = granted;
    state.choices_arrived = arrived;
    state.choices_released = released;
    state.unarrived_choice_offset = unarrived_choice;
    state.unarrived_row = unarrived_row;
    state.unarrived_worker = UINT32_MAX;
    return true;
}

template <typename ReadSlot>
void locate_row(
    CalendarImage image, const CalendarRangeHeader &header, NotifySlots slots, ReadSlot &read_slot,
    CalendarWatchdogState &state
) {
    if (header.worker_count == 0 || header.worker_count > PLATFORM_MAX_CORES) {
        state.flags |= CALENDAR_WATCHDOG_INVALID;
        return;
    }
    const auto *index = image.table<uint32_t>(header.worker_index_offset, header.worker_count + 1);
    const auto *ranges = image.table<CalendarRange>(header.range_offset, header.range_count);
    if (index == nullptr || ranges == nullptr || index[0] != 0 || index[header.worker_count] != header.range_count ||
        !std::is_sorted(index, index + header.worker_count + 1)) {
        state.flags |= CALENDAR_WATCHDOG_INVALID;
        return;
    }
    struct SearchRange {
        const CalendarRange *range;
        const CalendarExecutionRow *rows;
        uint32_t worker;
    };
    // The admitted ranges remain available for collective member lookup after row search retires them.
    std::array<SearchRange, RANGE_LIMIT> search_ranges;
    static_assert(RANGE_LIMIT <= UINT8_MAX + 1);
    std::array<uint8_t, RANGE_LIMIT> active;
    const uint32_t range_limit = std::min(header.range_count, RANGE_LIMIT);
    if (range_limit < header.range_count) state.flags |= CALENDAR_WATCHDOG_ROWS_CAPPED;
    uint32_t admitted_count = 0;
    uint32_t ranges_examined = 0;
    // Give each worker a range before admitting another range from the same worker.
    for (uint32_t ordinal = 0; ranges_examined < range_limit; ++ordinal) {
        for (uint32_t worker = 0; worker < header.worker_count && ranges_examined < range_limit; ++worker) {
            if (ordinal >= index[worker + 1] - index[worker]) continue;
            ++ranges_examined;
            const auto &range = ranges[index[worker] + ordinal];
            if (range.row_count == 0) continue;
            const auto *rows = image.table<CalendarExecutionRow>(range.rows_offset, range.row_count);
            if (rows == nullptr || image.table<CalendarDispatch>(range.binding_offset) == nullptr) {
                state.flags |= CALENDAR_WATCHDOG_INVALID;
                continue;
            }
            search_ranges[admitted_count] = {&range, rows, worker};
            active[admitted_count] = static_cast<uint8_t>(admitted_count);
            ++admitted_count;
        }
    }
    uint32_t active_count = admitted_count;
    uint32_t rows_examined = 0;
    // Inspect the same-depth prefix of each range. Retire exhausted ranges from the search.
    for (uint32_t row = 0; active_count != 0; ++row) {
        uint32_t remaining = 0;
        for (uint32_t i = 0; i < active_count; ++i) {
            if (rows_examined++ >= ROW_LIMIT) {
                state.flags |= CALENDAR_WATCHDOG_ROWS_CAPPED;
                return;
            }
            const uint8_t range_index = active[i];
            const auto &entry = search_ranges[range_index];
            const auto &range = *entry.range;
            const auto *rows = entry.rows;
            if (row + 1 < range.row_count) active[remaining++] = range_index;
            const auto *dispatch = image.dispatch(range, rows[row]);
            const auto *extra = dispatch == nullptr ? nullptr : image.extra(range, *dispatch);
            if (extra == nullptr) {
                state.flags |= CALENDAR_WATCHDOG_INVALID;
                continue;
            }
            if (extra->task_id != state.task) continue;
            state.flags |= CALENDAR_WATCHDOG_ROW;
            state.worker = entry.worker;
            state.row = row;
            sample_waits(image, range, rows[row], *dispatch, slots, read_slot, state);
            if (!sample_collective(image, range, rows, row, state) && row + 1 < range.row_count &&
                sample_collective(image, range, rows, row + 1, state))
                state.flags |= CALENDAR_WATCHDOG_NEXT_ROW;
            if (state.unarrived_choice_offset != 0) {
                for (uint32_t r = 0; r < admitted_count; ++r) {
                    const auto &candidate = search_ranges[r];
                    if (candidate.range->collective_choice_offset != state.unarrived_choice_offset) continue;
                    state.unarrived_worker = candidate.worker;
                    break;
                }
            }
            return;
        }
        active_count = remaining;
    }
}

#if __has_include(<pto/comm/async/urma/urma_types.hpp>)
inline void sample_recent_settled_token(
    uint64_t base, const PercounterControl &control, const UrmaWatchdogSnapshotHeader &header,
    const UrmaRunBinding *bindings, CalendarWatchdogState &state
) {
    if (header.settled == 0) return;
    const auto *groups = urma_watchdog_region<PercounterAsyncCompletion>(
        base, control.image_bytes, control.async_completions_offset, control.async_completion_capacity
    );
    if (groups == nullptr || control.async_completions_offset < sizeof(control) ||
        header.settled > control.async_completion_capacity)
        return;

    const uint64_t limit = std::min<uint64_t>(header.settled, 4);
    for (uint64_t n = 0; n < limit; ++n) {
        const uint64_t ref = header.settled - n;
        const auto &group = groups[ref - 1];
        if (urma_watchdog_load(group.calendar_defer_owner) != UINT64_MAX ||
            urma_watchdog_load(group.pending_mask) != 0 || urma_watchdog_load(group.completion_add_cmd) == 0)
            continue;
        // A settled record no longer carries its original count. Later entries can belong to a prior launch.
        const auto &entry = group.entries[0];
        if (urma_watchdog_load(entry.engine) != COMPLETION_ENGINE_URMA ||
            urma_watchdog_load(entry.completion_type) != COMPLETION_TYPE_URMA_EVENT_HANDLE ||
            urma_watchdog_load(entry._pad) != 0)
            continue;
        const uint64_t cookie = urma_watchdog_load(entry.backend_cookie);
        if (cookie == 0) continue;
        for (uint32_t b = 0; b < control.urma.count; ++b) {
            if (bindings[b].workspace != cookie) continue;
            const uint64_t target = urma_watchdog_load(entry.addr);
            UrmaWatchdogToken token{};
            token.sender_plus_one = urma_watchdog_load(group.urma_sender_plus_one);
            token.row = static_cast<uint32_t>(target >> 32);
            token.target_bb = static_cast<uint32_t>(target);
            token.target_cqe = urma_watchdog_load(entry.expected_value);
            (void)urma_watchdog_queue(bindings[b], token, false);
            state.flags |= CALENDAR_WATCHDOG_SETTLED_TOKEN;
            state.settled_group = ref;
            state.settled_row = token.row;
            state.settled_target_bb = token.target_bb;
            state.settled_target_cqe = token.target_cqe;
            if (token.queue_sampled) {
                state.flags |= CALENDAR_WATCHDOG_SETTLED_QUEUE;
                state.sq_head = token.sq_head;
                state.sq_tail = token.sq_tail;
                state.submitted_cqe = token.submitted_cqe;
                state.cq_tail = token.cq_tail;
            }
            return;
        }
    }
}
#endif

}  // namespace calendar_watchdog_detail

// Used only after the supervisor identifies a suspect stall and collects its initial timeout snapshot.
template <typename ReadSlot>
void capture_stalled_calendar(const PercounterControl &control, UrmaWatchdogSnapshot &snapshot, ReadSlot read_slot) {
    using namespace calendar_watchdog_detail;
    if (snapshot.header.version != URMA_WATCHDOG_PAYLOAD_VERSION || snapshot.header.flags != URMA_WATCHDOG_SAMPLED ||
        snapshot.header.token_count != 0 || snapshot.header.registered != snapshot.header.settled ||
        control.urma.count == 0)
        return;

    const uint64_t base = reinterpret_cast<uintptr_t>(&control);
    const auto *header =
        urma_watchdog_region<CalendarRangeHeader>(base, control.image_bytes, control.calendar_offset, 1);
    const auto *counters = urma_watchdog_region<PercounterCounter>(
        base, control.image_bytes, control.counters_offset, control.table_task_count
    );
    const auto *bindings =
        urma_watchdog_region<UrmaRunBinding>(base, control.image_bytes, control.urma.offset, control.urma.count);
    CalendarWatchdogState state{};
    if (header == nullptr || counters == nullptr || bindings == nullptr || control.calendar_offset < sizeof(control) ||
        control.counters_offset < sizeof(control) || control.urma.offset < sizeof(control) ||
        control.urma.count > BINDING_LIMIT) {
        state.flags |= CALENDAR_WATCHDOG_INVALID;
    } else {
        const CalendarImage image{reinterpret_cast<uintptr_t>(header), control.image_bytes - control.calendar_offset};
        const auto *table = image.table<uint64_t>(header->notify_slots_offset, header->notify_slots_count);
        if (header->notify_slots_count != 0) {
            if (table == nullptr) {
                state.flags |= CALENDAR_WATCHDOG_INVALID;
            } else {
                const uint32_t limit = std::min(header->notify_slots_count, SLOT_LIMIT);
                if (limit < header->notify_slots_count) state.flags |= CALENDAR_WATCHDOG_SLOTS_CAPPED;
                const NotifySlots slots{table, table + limit};
                if (find_incomplete_counter(control, counters, slots, read_slot, state))
                    locate_row(image, *header, slots, read_slot, state);
            }
        }
#if __has_include(<pto/comm/async/urma/urma_types.hpp>)
        sample_recent_settled_token(base, control, snapshot.header, bindings, state);
#endif
    }
    snapshot.header.flags |= URMA_WATCHDOG_CALENDAR;
    std::memcpy(snapshot.body, &state, sizeof(state));
}

}  // namespace simpler::percounter
