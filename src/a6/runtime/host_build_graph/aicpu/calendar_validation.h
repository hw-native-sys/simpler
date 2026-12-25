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

#include <cstdint>

#include "aicpu/cache_maintenance.h"
#include "common/memory_barrier.h"
#include "runtime.h"
#include "scheduler/calendar_lane_assembly.h"
#include "scheduler/calendar_wire.h"
#include "scheduler/wire_types.h"

namespace simpler::percounter {

template <typename T>
inline T *percounter_region(PercounterControl *control, uint64_t offset) {
    return reinterpret_cast<T *>(reinterpret_cast<uint8_t *>(control) + offset);
}

inline const uint64_t *percounter_calendar_slots(const CalendarRangeHeader &calendar) {
    return reinterpret_cast<const uint64_t *>(
        reinterpret_cast<const uint8_t *>(&calendar) + calendar.notify_slots_offset
    );
}

inline bool percounter_reset_calendar_notifications_partition(
    const CalendarRangeHeader &calendar, int32_t thread, int32_t threads
) {
    if (thread < 0 || threads <= 0 || thread >= threads) return false;
    const uint32_t total = calendar.notify_slots_count;
    const uint32_t lo =
        static_cast<uint32_t>((uint64_t{total} * static_cast<uint32_t>(thread)) / static_cast<uint32_t>(threads));
    const uint32_t hi =
        static_cast<uint32_t>((uint64_t{total} * static_cast<uint32_t>(thread + 1)) / static_cast<uint32_t>(threads));
    if (lo >= hi) return true;
    const auto *slots = percounter_calendar_slots(calendar);
    cache_invalidate_range(slots + lo, static_cast<size_t>(hi - lo) * sizeof(*slots));
    for (uint32_t i = lo; i < hi; ++i) {
        if (slots[i] == 0 || slots[i] % alignof(uint32_t) != 0) return false;
    }
    for (uint32_t i = lo; i < hi; ++i) {
        auto *word = reinterpret_cast<uint32_t *>(slots[i]);
        __atomic_store_n(word, 0U, __ATOMIC_RELAXED);
        cache_flush_range(word, sizeof(*word));
    }
    wmb();
    return true;
}

// Only complete, host-assembled calendars may reach START on A6.
inline bool validate_calendar_static_header(const Runtime *runtime, PercounterControl *control) {
    if (runtime == nullptr || control == nullptr || control->graph_invocation_count != 0 ||
        calendar_capacity(control) < sizeof(CalendarRangeHeader))
        return false;
    const auto &header = *calendar_header_at(control);
    cache_invalidate_range(&header, sizeof(header));
    if (header.worker_count > PLATFORM_MAX_CORES || header.worker_count > SCHEDULER_WORKER_CAPACITY ||
        header.source_bytes < sizeof(header) || header.execution_bytes != header.source_bytes ||
        header.execution_bytes > calendar_capacity(control) || header.lanes_offset < sizeof(header) ||
        !calendar_span<CalendarLane>(header.lanes_offset, header.worker_count, header.source_bytes))
        return false;
    if (header.barrier_count != 0) {
        if (header.barrier_kinds_offset < sizeof(header) ||
            !calendar_span<CalendarBarrierKind>(header.barrier_kinds_offset, header.barrier_count, header.source_bytes))
            return false;
        const auto *kinds = reinterpret_cast<const CalendarBarrierKind *>(
            reinterpret_cast<const uint8_t *>(&header) + header.barrier_kinds_offset
        );
        cache_invalidate_range(kinds, sizeof(*kinds) * header.barrier_count);
        for (uint32_t i = 0; i < header.barrier_count; ++i)
            if (kinds[i] < CalendarBarrierKind::Cube || kinds[i] > CalendarBarrierKind::VectorToMix) return false;
    }
    return header.worker_count != 0 && header.worker_count == static_cast<uint32_t>(runtime->get_worker_count()) &&
           header.boundary_count == 0 && header.boundary_graphs_offset == 0 && header.graph_order_offset == 0 &&
           header.initial_graph_invocation == 0 && header.bootstrap_lane_cut == 0 && header.progress_notify == 0 &&
           !header.has_deferred_tasks && control->completion_groups <= PLATFORM_CALENDAR_GROUPS &&
           header.notify_slots_count == control->completion_groups &&
           (header.notify_slots_count == 0 || header.notify_slots_offset >= sizeof(header)) &&
           calendar_span<uint64_t>(header.notify_slots_offset, header.notify_slots_count, header.source_bytes);
}
}  // namespace simpler::percounter
