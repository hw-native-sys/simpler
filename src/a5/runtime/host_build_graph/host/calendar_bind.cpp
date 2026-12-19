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
    const auto load_at = [&](uint32_t offset, auto *out_val) {
        std::memcpy(out_val, host_calendar + offset, sizeof(*out_val));
    };
    const auto store_at = [&](uint32_t offset, const auto &val) {
        std::memcpy(host_calendar + offset, &val, sizeof(val));
    };
    CalendarRangeHeader header{};
    load_at(0, &header);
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
            image.invocation_notify_resets.size() != layout.graph_invocation_count)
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
               !image.invocation_notify_resets.empty() || layout.graph_invocation_count != 0) {
        return false;
    }
    const bool remapped = has_graph_slots;
    if (remapped) {
        if (image.completion_slot_remap.size() != image.completion.slot_count ||
            image.fanin_slot_remap.size() != image.fanin_slot_count)
            return false;
    } else if (!image.completion_slot_remap.empty() || !image.fanin_slot_remap.empty()) {
        return false;
    }
    for (size_t i = 0; i < notifications.size(); ++i) {
        store_at(header.notify_slots_offset + static_cast<uint32_t>(i * sizeof(uint64_t)), notifications[i]);
    }
    if (has_graph_slots) {
        header.progress_notify = notifications.back();
        store_at(0, header);
    }
    const size_t slot_limit = has_graph_slots ? notifications.size() - 1 : notifications.size();
    const auto completion_slot = [&](uint32_t slot, size_t *out) {
        if (slot >= image.completion.slot_count) return false;
        *out = remapped ? image.completion_slot_remap[slot] : slot;
        return *out < slot_limit;
    };
    const auto fanin_slot = [&](uint32_t slot, size_t *out) {
        if (slot >= image.fanin_slot_count) return false;
        *out = remapped ? image.fanin_slot_remap[slot] : size_t{image.completion.slot_count} + slot;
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
    for (const auto &patch : image.waits) {
        switch (patch.kind) {
        case RangeCalendarImage::WaitKind::COMPLETION:
        case RangeCalendarImage::WaitKind::FUSED_PRODUCER: {
            if (patch.index >= layout.task_count || counters[patch.index].completion_notify_address == 0) return false;
            const bool fused = image.completion.tasks[patch.index].slot == UINT32_MAX;
            if (fused != (patch.kind == RangeCalendarImage::WaitKind::FUSED_PRODUCER)) return false;
            store_at(patch.offset, range_completion_wait(counters[patch.index], patch.index));
            break;
        }
        case RangeCalendarImage::WaitKind::BARRIER_DEFER:
            if (patch.index >= layout.task_count || patch.target == 0 || patch.target > CALENDAR_COUNT_MASK)
                return false;
            store_at(patch.offset, CalendarWait{CALENDAR_WAIT_GM_TARGET, (uint64_t{patch.index} << 32) | patch.target});
            break;
        case RangeCalendarImage::WaitKind::FANIN: {
            size_t slot = 0;
            if (!fanin_slot(patch.index, &slot)) return false;
            store_at(patch.offset, CalendarWait{notifications[slot] | CALENDAR_WAIT_NOTIFY, patch.target});
            break;
        }
        case RangeCalendarImage::WaitKind::FUSED_FANIN: {
            if (patch.index >= image.fused_fanins.size()) return false;
            const auto &group = image.fused_fanins[patch.index];
            size_t slot = 0;
            if (!fanin_slot(group.slot, &slot)) return false;
            const uint64_t target = (uint64_t{group.producer_count} << 32) | group.credits;
            store_at(patch.offset, CalendarWait{notifications[slot] | CALENDAR_WAIT_FUSED_FANIN, target});
            break;
        }
        }
    }
    if (has_graph_slots) {
        auto *invocations = region_at<PercounterGraphInvocation>(host, layout.graph_invocations_offset);
        for (size_t rank = 0; rank < layout.graph_invocation_count; ++rank) {
            invocations[rank].notify_reset_begin = image.invocation_notify_resets[rank].begin;
            invocations[rank].notify_reset_end = image.invocation_notify_resets[rank].end;
        }
    }
    for (const auto &patch : image.dispatches) {
        const auto &counter = counters[patch.global_task];
        const bool barrier_only =
            !image.barrier_only_completion.empty() && image.barrier_only_completion[patch.global_task];
        if (counter.completion_notify_address == 0 && !barrier_only) return false;
        const uint32_t base_offset = patch.offset;
        const uint64_t done_add_cmd = barrier_only ? 0 : range_add_command(counter);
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
