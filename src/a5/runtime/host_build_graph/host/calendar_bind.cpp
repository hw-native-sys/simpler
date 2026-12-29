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
#include "scheduler/argument_replicas.h"

#include <algorithm>

namespace simpler::percounter {

namespace {

uint64_t range_add_command(const PercounterCounter &counter) {
    return a5_soc_sram_add_address(counter.completion_notify_address);
}

bool resolve_wait_patch(
    const CalendarBindings &image, const CalendarImage::WaitPatch &patch, const PercounterLayout &layout,
    const PercounterCounter *counters, const uint64_t *notifications, size_t notification_count,
    size_t first_fanin_slot, CalendarWait *out
) {
    switch (patch.kind) {
    case CalendarImage::WaitKind::COMPLETION:
    case CalendarImage::WaitKind::FUSED_PRODUCER: {
        if (patch.index >= layout.task_count || counters[patch.index].completion_notify_address == 0) return false;
        const bool fused = image.completion.tasks[patch.index].slot == UINT32_MAX;
        if (fused != (patch.kind == CalendarImage::WaitKind::FUSED_PRODUCER)) return false;
        *out = range_completion_wait(counters[patch.index], patch.index);
        return true;
    }
    case CalendarImage::WaitKind::BARRIER_DEFER:
        if (patch.index >= layout.task_count || patch.target == 0 || patch.target > CALENDAR_COUNT_MASK) return false;
        *out = CalendarWait{CALENDAR_WAIT_GM_TARGET, (uint64_t{patch.index} << 32) | patch.target};
        return true;
    case CalendarImage::WaitKind::FANIN: {
        const size_t slot = first_fanin_slot + patch.index;
        if (slot >= notification_count) return false;
        *out = CalendarWait{notifications[slot] | CALENDAR_WAIT_NOTIFY, patch.target};
        return true;
    }
    case CalendarImage::WaitKind::FUSED_FANIN: {
        if (patch.index >= image.fused_fanins.size()) return false;
        const auto &group = image.fused_fanins[patch.index];
        const size_t slot = first_fanin_slot + group.slot;
        if (slot >= notification_count) return false;
        const uint64_t target = (uint64_t{group.producer_count} << 32) | group.credits;
        *out = CalendarWait{notifications[slot] | CALENDAR_WAIT_FUSED_FANIN, target};
        return true;
    }
    }
    return false;
}

}  // namespace

CalendarWait range_completion_wait(const PercounterCounter &counter, uint32_t task) {
    if (counter.calendar_defer_bit == 0)
        return {counter.completion_notify_address | CALENDAR_WAIT_NOTIFY, counter.completion_notify_target};
    const auto bit = static_cast<uint32_t>(__builtin_ctz(counter.calendar_defer_bit));
    return {
        counter.completion_notify_address | CALENDAR_WAIT_DEFER,
        (uint64_t{task} << 32) | (uint64_t{bit} << 24) | counter.completion_notify_target
    };
}

bool bind_calendar_to_buffer(
    const CalendarImage &calendar, const PercounterLayout &layout, void *host, std::byte *host_calendar,
    size_t calendar_upload, const std::vector<uint64_t> &mapping, size_t first_notification
) {
    if (host == nullptr || host_calendar == nullptr || calendar_upload < sizeof(CalendarHeader) ||
        calendar_upload != calendar.header.source_bytes)
        return false;
    const auto store_at = [&](uint32_t offset, const auto &val) {
        std::memcpy(host_calendar + offset, &val, sizeof(val));
    };
    const auto &header = calendar.header;
    const auto &image = calendar.bindings();
    const size_t notification_count = header.notify_slots_count;
    if (first_notification > mapping.size() || notification_count > mapping.size() - first_notification ||
        calendar.task_count != layout.task_count || image.completion.tasks.size() > layout.task_count ||
        image.barrier_only_completion.size() != image.completion.tasks.size())
        return false;
    const auto *notifications = mapping.data();
    if (first_notification != 0) notifications += first_notification;
    const uint32_t stride = image.dispatch_stride;
    const uint32_t execution_stride = header.patch_offset ? header.replica_stride : stride;
    if (image.auxiliary_end > calendar_upload ||
        (header.patch_offset &&
         (header.outer_bindings != image.dispatch_begin || header.outer_stride != stride ||
          header.dispatch_offset < header.source_bytes || execution_stride < stride ||
          header.dispatch_offset + uint64_t{execution_stride} * CALENDAR_DISPATCH_REPLICAS > header.graph_output_end ||
          header.graph_output_end > header.execution_bytes)))
        return false;
    const uint32_t inline_delta = header.patch_offset ? header.dispatch_offset - header.outer_bindings : 0;
    for (size_t i = 0; i < notification_count; ++i) {
        if (a5_soc_sram_add_address(notifications[i]) == 0) return false;
    }
    if (notification_count != 0) {
        std::memcpy(host_calendar + header.notify_slots_offset, notifications, notification_count * sizeof(uint64_t));
    }
    if (header.boundary_count != 0 || header.graph_order_offset != 0) {
        if (notification_count == 0 || uint64_t{header.boundary_count} + header.worker_count > CALENDAR_COUNT_MASK)
            return false;
        const uint64_t progress_notify = notifications[notification_count - 1];
        store_at(offsetof(CalendarHeader, progress_notify), progress_notify);
    }
    auto *counters = region_at<PercounterCounter>(host, layout.counters_offset);
    for (size_t task_id = 0; task_id < image.completion.tasks.size(); ++task_id) {
        const auto &mapped = image.completion.tasks[task_id];
        if (mapped.slot == UINT32_MAX) continue;
        if (mapped.slot >= calendar.completion.slot_count) return false;
        auto &counter = counters[task_id];
        counter.completion_notify_address = notifications[mapped.slot];
        counter.completion_notify_target = mapped.target;
        counter.calendar_defer_bit = mapped.defer_bit;
    }
    auto *control = region_at<PercounterControl>(host, layout.control_offset);
    std::copy(calendar.sync_widths.begin(), calendar.sync_widths.end(), control->max_sync_blocks);
    const size_t first_fanin_slot = calendar.completion.slot_count;
    for (const auto &group : image.fused_fanins) {
        const size_t slot = first_fanin_slot + group.slot;
        if (slot >= notification_count) return false;
        for (uint32_t member = 0; member < group.producer_count; ++member) {
            const uint32_t producer = group.producers[member];
            if (producer >= layout.task_count || counters[producer].completion_notify_address != 0) return false;
            auto &counter = counters[producer];
            counter.completion_notify_address = notifications[slot];
            counter.completion_notify_target = group.credits;
            if ((group.defer_mask & (uint32_t{1} << member)) != 0)
                counter.calendar_defer_bit = uint32_t{1} << (24 + member);
        }
    }
    for (const auto &patch : image.waits) {
        if (patch.inlined) continue;
        CalendarWait wait{};
        if (!resolve_wait_patch(
                image, patch, layout, counters, notifications, notification_count, first_fanin_slot, &wait
            ))
            return false;
        store_at(patch.offset, wait);
    }
    for (const auto &patch : image.dispatches) {
        const auto &counter = counters[patch.global_task];
        const bool barrier_only =
            !image.barrier_only_completion.empty() && image.barrier_only_completion[patch.global_task];
        if (counter.completion_notify_address == 0 && !barrier_only) return false;
        const uint32_t base_offset = patch.offset;
        auto dispatch = patch.record();
        const bool has_inline_wait = patch.inline_wait_index != UINT32_MAX;
        if (has_inline_wait) {
            if (!resolve_wait_patch(
                    image, image.waits[patch.inline_wait_index], layout, counters, notifications, notification_count,
                    first_fanin_slot, &dispatch.inline_wait
                ))
                return false;
            dispatch.waits_offset += inline_delta;
        }
        dispatch.done_add_cmd = barrier_only ? 0 : range_add_command(counter);
        dispatch.kernel_entry = counter.function_addresses[patch.role];
        dispatch.kernel_id = static_cast<uint32_t>(counter.kernel_ids[patch.role]);
        dispatch.args_address = counter.arguments_address;
        dispatch.prefetch_word = calendar_argument_prefetch_word(counter.prefetch);
        const auto first_wait = dispatch.waits_offset;
        store_at(base_offset, dispatch);

        const bool has_arg_replicas = counter.argument_replica_base != 0;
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
            const uint32_t displacement = replica * execution_stride;
            if (has_arg_replicas) {
                dispatch.args_address = replica_args_addr;
                replica_args_addr += replica_copy_bytes;
            }
            // External waits and extras use image offsets. Only an inline wait moves with its dispatch.
            if (has_inline_wait) {
                dispatch.waits_offset = first_wait + displacement;
            }
            store_at(base_offset + replica * stride, dispatch);
        }
    }
    for (const auto &patch : image.extras) {
        store_at(
            patch.offset + offsetof(CalendarExecutionExtra, predicate_address),
            counters[patch.global_task].predicate_address
        );
    }
    return true;
}

}  // namespace simpler::percounter
