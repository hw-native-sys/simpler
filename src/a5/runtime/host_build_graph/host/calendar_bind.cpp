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

template <typename FaninSlot>
bool resolve_wait_patch(
    const RangeCalendarImage &image, const RangeCalendarImage::WaitPatch &patch, const PercounterLayout &layout,
    const PercounterCounter *counters, const std::vector<uint64_t> &notifications, const FaninSlot &fanin_slot,
    CalendarWait *out
) {
    switch (patch.kind) {
    case RangeCalendarImage::WaitKind::COMPLETION:
    case RangeCalendarImage::WaitKind::FUSED_PRODUCER: {
        if (patch.index >= layout.task_count || counters[patch.index].completion_notify_address == 0) return false;
        const bool fused = image.completion.tasks[patch.index].slot == UINT32_MAX;
        if (fused != (patch.kind == RangeCalendarImage::WaitKind::FUSED_PRODUCER)) return false;
        *out = range_completion_wait(counters[patch.index], patch.index);
        return true;
    }
    case RangeCalendarImage::WaitKind::BARRIER_DEFER:
        if (patch.index >= layout.task_count || patch.target == 0 || patch.target > CALENDAR_COUNT_MASK) return false;
        *out = CalendarWait{CALENDAR_WAIT_GM_TARGET, (uint64_t{patch.index} << 32) | patch.target};
        return true;
    case RangeCalendarImage::WaitKind::FANIN: {
        size_t slot = 0;
        if (!fanin_slot(patch.index, &slot)) return false;
        *out = CalendarWait{notifications[slot] | CALENDAR_WAIT_NOTIFY, patch.target};
        return true;
    }
    case RangeCalendarImage::WaitKind::FUSED_FANIN: {
        if (patch.index >= image.fused_fanins.size()) return false;
        const auto &group = image.fused_fanins[patch.index];
        size_t slot = 0;
        if (!fanin_slot(group.slot, &slot)) return false;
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

bool bind_range_calendar_to_buffer(
    const RangeCalendarImage &image, const PercounterLayout &layout, void *host, std::byte *host_calendar,
    size_t calendar_upload, const std::vector<uint64_t> &notifications
) {
    if (host == nullptr || host_calendar == nullptr || calendar_upload < sizeof(CalendarRangeHeader) ||
        calendar_upload != image.bytes.size())
        return false;
    const auto store_at = [&](uint32_t offset, const auto &val) {
        std::memcpy(host_calendar + offset, &val, sizeof(val));
    };
    const CalendarRangeHeader header = image.load<CalendarRangeHeader>(0);
    if (image.completion.tasks.size() != layout.task_count || notifications.size() != header.notify_slots_count)
        return false;
    for (size_t i = 0; i < notifications.size(); ++i) {
        if (a5_soc_sram_add_address(notifications[i]) == 0) return false;
    }
    const bool has_graph_slots = header.boundary_count != 0 || header.graph_order_offset != 0;
    if (has_graph_slots) {
        if (notifications.empty() || uint64_t{header.boundary_count} + header.worker_count > CALENDAR_COUNT_MASK ||
            header.notify_reset_flags != CALENDAR_NOTIFY_PHASE_PARTITION ||
            header.head_notify_slots_count >= notifications.size() || layout.graph_invocation_count == 0 ||
            layout.graph_invocations_offset == 0 ||
            image.invocation_notify_resets.size() != layout.graph_invocation_count ||
            image.completion_slot_remap.size() != image.completion.slot_count ||
            image.fanin_slot_remap.size() != image.fanin_slot_count)
            return false;
        const size_t graph_slot_limit = notifications.size() - 1;
        for (const auto &range : image.invocation_notify_resets) {
            if (range.begin > range.end ||
                (range.begin != range.end ?
                     (range.begin < header.head_notify_slots_count || range.end > graph_slot_limit) :
                     (range.begin != 0 && range.end > graph_slot_limit)))
                return false;
        }
    } else if (header.notify_reset_flags != 0 || header.head_notify_slots_count != 0 ||
               !image.invocation_notify_resets.empty() || layout.graph_invocation_count != 0 ||
               !image.completion_slot_remap.empty() || !image.fanin_slot_remap.empty()) {
        return false;
    }
    if (!notifications.empty()) {
        std::memcpy(
            host_calendar + header.notify_slots_offset, notifications.data(), notifications.size() * sizeof(uint64_t)
        );
    }
    if (has_graph_slots) {
        const uint64_t progress_notify = notifications.back();
        store_at(offsetof(CalendarRangeHeader, progress_notify), progress_notify);
    }
    const size_t slot_limit = has_graph_slots ? notifications.size() - 1 : notifications.size();
    const auto completion_slot = [&](uint32_t slot, size_t *out) {
        if (slot >= image.completion.slot_count) return false;
        *out = has_graph_slots ? image.completion_slot_remap[slot] : slot;
        return *out < slot_limit;
    };
    const auto fanin_slot = [&](uint32_t slot, size_t *out) {
        if (slot >= image.fanin_slot_count) return false;
        *out = has_graph_slots ? image.fanin_slot_remap[slot] : size_t{image.completion.slot_count} + slot;
        return *out < slot_limit;
    };

    auto *counters = region_at<PercounterCounter>(host, layout.counters_offset);
    for (size_t task_id = 0; task_id < image.completion.tasks.size(); ++task_id) {
        const auto &mapped = image.completion.tasks[task_id];
        if (mapped.slot == UINT32_MAX) continue;
        size_t slot = 0;
        if (!completion_slot(mapped.slot, &slot)) return false;
        auto &counter = counters[task_id];
        counter.completion_notify_address = notifications[slot];
        counter.completion_notify_target = mapped.target;
        counter.calendar_defer_bit = mapped.defer_bit;
    }
    auto *control = region_at<PercounterControl>(host, layout.control_offset);
    std::copy(image.sync_widths.begin(), image.sync_widths.end(), control->max_sync_blocks);
    for (const auto &group : image.fused_fanins) {
        size_t slot = 0;
        if (!fanin_slot(group.slot, &slot)) return false;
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
    size_t inlined_waits_expected = 0;
    for (const auto &patch : image.waits) {
        if (patch.inlined) {
            ++inlined_waits_expected;
            continue;
        }
        CalendarWait wait{};
        if (!resolve_wait_patch(image, patch, layout, counters, notifications, fanin_slot, &wait)) return false;
        store_at(patch.offset, wait);
    }
    if (has_graph_slots) {
        auto *invocations = region_at<PercounterGraphInvocation>(host, layout.graph_invocations_offset);
        for (size_t rank = 0; rank < layout.graph_invocation_count; ++rank) {
            invocations[rank].notify_reset_begin = image.invocation_notify_resets[rank].begin;
            invocations[rank].notify_reset_end = image.invocation_notify_resets[rank].end;
        }
    }
    const std::byte *source_bytes = image.bytes.data();
    size_t inlined_waits_bound = 0;
    for (const auto &patch : image.dispatches) {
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
            if (!resolve_wait_patch(
                    image, wait_patch, layout, counters, notifications, fanin_slot, &dispatch.inline_wait
                ))
                return false;
            ++inlined_waits_bound;
        } else if (patch.inline_wait_index != UINT32_MAX) {
            return false;
        }
        dispatch.done_add_cmd = barrier_only ? 0 : range_add_command(counter);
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
