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

bool bind_range_calendar_to_buffer(
    const RangeCalendarImage &image, const PercounterLayout &layout, void *host, std::byte *host_calendar,
    size_t calendar_upload, const std::vector<uint64_t> &progress
) {
    if (host == nullptr || host_calendar == nullptr || calendar_upload < sizeof(CalendarRangeHeader) ||
        calendar_upload != image.bytes.size())
        return false;
    const auto load_at = [&](uint32_t offset, auto *out_val) {
        std::memcpy(out_val, host_calendar + offset, sizeof(*out_val));
    };
    const auto store_at = [&](uint32_t offset, const auto &val) {
        std::memcpy(host_calendar + offset, &val, sizeof(val));
    };
    CalendarRangeHeader header{};
    load_at(0, &header);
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
        header.progress_notify = progress.back();
        store_at(0, header);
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
        counter.calendar_defer_bit = mapped.defer_bit;
    }
    auto *control = region_at<PercounterControl>(host, layout.control_offset);
    control->completion_groups = image.completion.slot_count;
    std::copy(image.sync_widths.begin(), image.sync_widths.end(), control->max_sync_blocks);
    for (const auto &patch : image.waits) {
        if (patch.kind != RangeCalendarImage::WaitKind::COMPLETION || patch.index >= layout.task_count) return false;
        const auto &task = image.completion.tasks[patch.index];
        if (task.slot >= image.completion.slot_count) return false;
        const uint64_t target = (uint64_t{task.slot + 1} << 32) | task.target;
        store_at(patch.offset, CalendarWait{progress[task.slot], target});
    }
    for (const auto &patch : image.dispatches) {
        if (patch.global_task >= layout.task_count || (patch.graph_body && !has_graph)) return false;
        const auto &counter = counters[patch.global_task];
        const bool barrier_only =
            !image.barrier_only_completion.empty() && image.barrier_only_completion[patch.global_task];
        if (counter.completion_notify_address == 0 && !barrier_only) return false;
        const uint32_t base_offset = patch.offset;
        const uint64_t done_add_cmd = barrier_only ? 0 : uint64_t{image.completion.tasks[patch.global_task].slot} + 1;
        // Update fields in place and copy raw bytes to replicas so struct padding stays deterministically zero.
        store_at(base_offset + offsetof(CalendarDispatch, done_add_cmd), done_add_cmd);
        if (!patch.graph_body) {
            store_at(base_offset + offsetof(CalendarDispatch, kernel_entry), counter.function_addresses[patch.role]);
            store_at(base_offset + offsetof(CalendarDispatch, args_address), counter.arguments_address);
            store_at(
                base_offset + offsetof(CalendarDispatch, prefetch_word),
                calendar_argument_prefetch_word(counter.prefetch)
            );
        }
        uint32_t base_waits_offset = 0;
        load_at(base_offset + offsetof(CalendarDispatch, waits_offset), &base_waits_offset);
        const bool has_inline_wait = base_waits_offset == base_offset + offsetof(CalendarDispatch, inline_wait);
        for (uint32_t replica = 1; replica < CALENDAR_DISPATCH_REPLICAS; ++replica) {
            const uint32_t displacement = replica * patch.replica_stride;
            const uint32_t replica_offset = base_offset + displacement;
            std::memcpy(host_calendar + replica_offset, host_calendar + base_offset, sizeof(CalendarDispatch));
            if (!patch.graph_body && counter.argument_replica_base != 0) {
                auto prefetch = counter.prefetch;
                prefetch.tensor_distance = prefetch.tensor_bytes;
                store_at(
                    replica_offset + offsetof(CalendarDispatch, prefetch_word),
                    calendar_argument_prefetch_word(prefetch)
                );
                store_at(
                    replica_offset + offsetof(CalendarDispatch, args_address),
                    counter.argument_replica_base + prefetch.tensor_bytes +
                        (replica - 1) *
                            calendar_argument_copy_bytes(prefetch.tensor_bytes / sizeof(simpler::hbg::Tensor))
                );
            }
            // External waits and extras use image offsets. Only an inline wait moves with its dispatch.
            if (has_inline_wait) {
                store_at(replica_offset + offsetof(CalendarDispatch, waits_offset), base_waits_offset + displacement);
            }
        }
    }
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
