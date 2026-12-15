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

bool bind_range_calendar(
    RangeCalendarImage &image, const PercounterLayout &layout, void *host, const std::vector<uint64_t> &notifications
) {
    auto header = image.load<CalendarRangeHeader>(0);
    if (image.completion.tasks.size() != layout.task_count || notifications.size() != header.notify_slots_count)
        return false;
    for (size_t i = 0; i < notifications.size(); ++i) {
        if (a5_soc_sram_add_address(notifications[i]) == 0) return false;
        image.store(header.notify_slots_offset + static_cast<uint32_t>(i * sizeof(uint64_t)), notifications[i]);
    }
    if (header.graph_order_offset != 0 || header.replay_steps > 1) {
        if (notifications.empty() || calendar_progress_target(header) > CALENDAR_COUNT_MASK) return false;
        header.progress_notify = notifications.back();
        image.store(0, header);
    }
    auto *counters = region_at<PercounterCounter>(host, layout.counters_offset);
    const bool replay = header.replay_steps > 1;
    std::vector<uint32_t> period_credits;
    if (replay) {
        period_credits.resize(image.completion.slot_count);
        for (const auto &task : image.completion.tasks) {
            if (task.slot == UINT32_MAX) continue;
            if (task.slot >= period_credits.size() || uint64_t{task.target} * header.replay_steps > CALENDAR_COUNT_MASK)
                return false;
            period_credits[task.slot] = std::max(period_credits[task.slot], task.target);
        }
    }
    for (size_t task_id = 0; task_id < image.completion.tasks.size(); ++task_id) {
        const auto &mapped = image.completion.tasks[task_id];
        if (mapped.slot == UINT32_MAX) continue;
        if (mapped.slot >= image.completion.slot_count) return false;
        auto &counter = counters[task_id];
        counter.completion_notify_address = notifications[mapped.slot];
        counter.completion_notify_target = mapped.target;
        counter.calendar_defer_bit = mapped.defer_bit;
    }
    auto *control = region_at<PercounterControl>(host, layout.control_offset);
    std::copy(image.sync_widths.begin(), image.sync_widths.end(), control->max_sync_blocks);
    const size_t first_fanin_slot = image.completion.slot_count;
    for (const auto &group : image.fused_fanins) {
        if (replay && uint64_t{group.credits} * header.replay_steps > CALENDAR_COUNT_MASK) return false;
        const size_t slot = first_fanin_slot + group.slot;
        if (slot >= notifications.size()) return false;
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
            auto wait = range_completion_wait(counters[patch.index], patch.index);
            if (replay) {
                const uint32_t period = fused ? counters[patch.index].completion_notify_target :
                                                period_credits[image.completion.tasks[patch.index].slot];
                wait.target |= uint64_t{period} << 32;
            }
            image.store(patch.offset, wait);
            break;
        }
        case RangeCalendarImage::WaitKind::BARRIER_DEFER:
            if (patch.index >= layout.task_count || patch.target == 0 || patch.target > CALENDAR_COUNT_MASK)
                return false;
            image.store(
                patch.offset, CalendarWait{CALENDAR_WAIT_GM_TARGET, (uint64_t{patch.index} << 32) | patch.target}
            );
            break;
        case RangeCalendarImage::WaitKind::FANIN: {
            const size_t slot = first_fanin_slot + patch.index;
            if (slot >= notifications.size() ||
                (replay && uint64_t{patch.target} * header.replay_steps > CALENDAR_COUNT_MASK))
                return false;
            const uint64_t target = (replay ? uint64_t{patch.target} << 32 : 0) | patch.target;
            image.store(patch.offset, CalendarWait{notifications[slot] | CALENDAR_WAIT_NOTIFY, target});
            break;
        }
        case RangeCalendarImage::WaitKind::FUSED_FANIN: {
            if (patch.index >= image.fused_fanins.size()) return false;
            const auto &group = image.fused_fanins[patch.index];
            const size_t slot = first_fanin_slot + group.slot;
            if (slot >= notifications.size()) return false;
            const uint64_t target = (uint64_t{group.producer_count} << 32) | group.credits;
            image.store(patch.offset, CalendarWait{notifications[slot] | CALENDAR_WAIT_FUSED_FANIN, target});
            break;
        }
        }
    }
    for (const auto &patch : image.dispatches) {
        auto record = image.load<CalendarDispatch>(patch.offset);
        const auto &counter = counters[patch.global_task];
        const bool barrier_only =
            !image.barrier_only_completion.empty() && image.barrier_only_completion[patch.global_task];
        if (counter.completion_notify_address == 0 && !barrier_only) return false;
        record.done_add_cmd = barrier_only ? 0 : range_add_command(counter);
        if (!patch.graph_body) {
            record.kernel_entry = counter.function_addresses[patch.role];
            record.args_address = counter.arguments_address;
            record.prefetch_word = calendar_argument_prefetch_word(counter.prefetch);
        }
        for (uint32_t replica = 0; replica < CALENDAR_DISPATCH_REPLICAS; ++replica) {
            const uint32_t displacement = replica * patch.replica_stride;
            auto copy = record;
            if (!patch.graph_body && replica != 0 && counter.argument_replica_base != 0) {
                auto prefetch = counter.prefetch;
                prefetch.tensor_distance = prefetch.tensor_bytes;
                copy.prefetch_word = calendar_argument_prefetch_word(prefetch);
                copy.args_address =
                    counter.argument_replica_base + prefetch.tensor_bytes +
                    (replica - 1) * calendar_argument_copy_bytes(prefetch.tensor_bytes / sizeof(simpler::hbg::Tensor));
            }
            // External waits and extras use image offsets. Only an inline wait moves with its dispatch.
            if (record.waits_offset == patch.offset + offsetof(CalendarDispatch, inline_wait))
                copy.waits_offset += displacement;
            image.store(patch.offset + displacement, copy);
        }
    }
    for (const auto &patch : image.extras) {
        if (patch.graph_body) continue;
        auto extra = image.load<CalendarExecutionExtra>(patch.offset);
        extra.predicate_address = counters[patch.global_task].predicate_address;
        image.store(patch.offset, extra);
    }
    return true;
}

}  // namespace simpler::percounter
