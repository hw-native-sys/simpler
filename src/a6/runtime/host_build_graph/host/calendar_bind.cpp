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

#include "calendar_image.h"
#include "host/scheduler_notification_address.h"
#include "scheduler/argument_replicas.h"

#include <algorithm>

namespace simpler::percounter {

namespace {

bool bind_wait(
    const RangeCalendarImage &image, const RangeCalendarImage::WaitPatch &patch, const std::vector<uint64_t> &progress,
    CalendarWait *out
) {
    if (patch.kind != RangeCalendarImage::WaitKind::COMPLETION || patch.index >= image.completion.tasks.size())
        return false;
    const auto &task = image.completion.tasks[patch.index];
    if (task.slot >= image.completion.slot_count || task.target == 0) return false;
    *out = CalendarWait{progress[task.slot], (uint64_t{task.slot + 1} << 32) | task.target};
    return true;
}

}  // namespace

bool bind_range_calendar_to_buffer(
    const RangeCalendarImage &image, const PercounterLayout &layout, void *host, std::byte *host_calendar,
    size_t calendar_upload, const std::vector<uint64_t> &progress
) {
    if (host == nullptr || host_calendar == nullptr || calendar_upload < sizeof(CalendarRangeHeader) ||
        calendar_upload != image.bytes.size())
        return false;
    const auto store_at = [&](uint32_t offset, const auto &val) {
        std::memcpy(host_calendar + offset, &val, sizeof(val));
    };
    const CalendarRangeHeader header = image.load<CalendarRangeHeader>(0);
    if (image.completion.tasks.size() != layout.task_count || progress.size() != header.notify_slots_count)
        return false;
    const size_t groups = image.completion.slot_count;
    const bool has_graph = header.graph_order_offset != 0;
    if (groups > PLATFORM_CALENDAR_GROUPS || progress.size() != groups + has_graph || header.has_deferred_tasks ||
        (!has_graph && header.boundary_count))
        return false;
    if (has_graph) {
        if (!scheduler_soc_sram_add_address(progress.back()) ||
            uint64_t{header.boundary_count} + header.worker_count > CALENDAR_COUNT_MASK)
            return false;
        const uint64_t progress_notify = progress.back();
        store_at(offsetof(CalendarRangeHeader, progress_notify), progress_notify);
    }
    for (size_t i = 0; i < progress.size(); ++i) {
        if (i < groups && (!progress[i] || progress[i] % alignof(CalendarExitProgress))) return false;
        store_at(header.notify_slots_offset + static_cast<uint32_t>(i * sizeof(uint64_t)), progress[i]);
    }
    auto *counters = region_at<PercounterCounter>(host, layout.counters_offset);
    for (size_t task_id = 0; task_id < image.completion.tasks.size(); ++task_id) {
        const auto &mapped = image.completion.tasks[task_id];
        if (mapped.slot == UINT32_MAX) continue;
        if (mapped.slot >= image.completion.slot_count) return false;
        if (!mapped.target || mapped.target > CALENDAR_COUNT_MASK || mapped.defer_bit) return false;
        auto &counter = counters[task_id];
        counter.completion_notify_address = progress[mapped.slot];
        counter.completion_notify_target = mapped.target;
    }
    auto *control = region_at<PercounterControl>(host, layout.control_offset);
    control->completion_groups = image.completion.slot_count;
    std::copy(image.sync_widths.begin(), image.sync_widths.end(), control->max_sync_blocks);
    size_t inlined_waits_expected = 0;
    for (const auto &patch : image.waits) {
        if (patch.inlined) {
            ++inlined_waits_expected;
            continue;
        }
        CalendarWait wait{};
        if (!bind_wait(image, patch, progress, &wait)) return false;
        store_at(patch.offset, wait);
    }
    const std::byte *source_bytes = image.bytes.data();
    size_t inlined_waits_bound = 0;
    for (const auto &patch : image.dispatches) {
        if (patch.global_task >= layout.task_count || (patch.graph_body && !has_graph)) return false;
        const auto &counter = counters[patch.global_task];
        const bool barrier_only =
            !image.barrier_only_completion.empty() && image.barrier_only_completion[patch.global_task];
        if (counter.completion_notify_address == 0 && !barrier_only) return false;
        const uint32_t base_offset = patch.offset;
        // Read base bytes from cacheable image storage, patch on stack, and emit one
        // contiguous write per replica without reading back from pinned host_calendar.
        CalendarDispatch dispatch{};
        std::memcpy(&dispatch, source_bytes + base_offset, sizeof(dispatch));
        const uint32_t base_waits_offset = dispatch.waits_offset;
        const bool has_inline_wait = base_waits_offset == base_offset + offsetof(CalendarDispatch, inline_wait);
        if (has_inline_wait) {
            if (patch.inline_wait_index == UINT32_MAX || patch.inline_wait_index >= image.waits.size()) return false;
            const auto &wait_patch = image.waits[patch.inline_wait_index];
            if (!wait_patch.inlined || wait_patch.offset != base_waits_offset) return false;
            if (!bind_wait(image, wait_patch, progress, &dispatch.inline_wait)) return false;
            ++inlined_waits_bound;
        } else if (patch.inline_wait_index != UINT32_MAX) {
            return false;
        }
        dispatch.done_add_cmd = barrier_only ? 0 : uint64_t{image.completion.tasks[patch.global_task].slot} + 1;
        if (!patch.graph_body) {
            dispatch.kernel_entry = counter.function_addresses[patch.role];
            dispatch.kernel_id = static_cast<uint32_t>(counter.kernel_ids[patch.role]);
            dispatch.args_address = counter.arguments_address;
            dispatch.prefetch_word = calendar_argument_prefetch_word(counter.prefetch);
        }
        store_at(base_offset, dispatch);

        const bool has_arg_replicas = !patch.graph_body && counter.argument_replica_base != 0;
        uint64_t replica_args_addr = 0;
        size_t replica_copy_bytes = 0;
        if (has_arg_replicas) {
            auto prefetch = counter.prefetch;
            prefetch.tensor_distance = prefetch.tensor_bytes;
            dispatch.prefetch_word = calendar_argument_prefetch_word(prefetch);
            replica_args_addr = counter.argument_replica_base + prefetch.tensor_bytes;
            replica_copy_bytes = calendar_argument_copy_bytes(prefetch.tensor_bytes / sizeof(simpler::hbg::Tensor));
        }
        for (uint32_t replica = 1; replica < CALENDAR_DISPATCH_REPLICAS; ++replica) {
            const uint32_t displacement = replica * patch.replica_stride;
            const uint32_t replica_offset = base_offset + displacement;
            if (has_arg_replicas) {
                dispatch.args_address = replica_args_addr;
                replica_args_addr += replica_copy_bytes;
            }
            // External waits and extras use image offsets. Only an inline wait moves with its dispatch.
            if (has_inline_wait) {
                dispatch.waits_offset = base_waits_offset + displacement;
            }
            store_at(replica_offset, dispatch);
        }
    }
    if (inlined_waits_bound != inlined_waits_expected) return false;
    for (const auto &patch : image.extras) {
        if (patch.graph_body) continue;
        store_at(
            patch.offset + offsetof(CalendarExecutionExtra, predicate_address),
            counters[patch.global_task].predicate_address
        );
    }
    return true;
}

bool bind_range_calendar(
    RangeCalendarImage &image, const PercounterLayout &layout, void *host, const std::vector<uint64_t> &notifications
) {
    return bind_range_calendar_to_buffer(image, layout, host, image.bytes.data(), image.bytes.size(), notifications);
}

}  // namespace simpler::percounter
