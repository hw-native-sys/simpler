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

#include "aicpu/device_time.h"
#include "host/scheduler_notification_address.h"
#include "scheduler/calendar_lane_assembly.h"
#include "scheduler/calendar_prefix.h"

namespace simpler::percounter {

inline bool calendar_completion_storage_valid(const CalendarHeader &header) {
    if (header.completion_slots == 0) return !header.completion_ranges && !header.prefix_offset && !header.split_chains;
    const auto stride = calendar_prefix_stride(header.completion_slots);
    return header.completion_slots < header.notify_slots_count && header.split_chains <= 1 &&
           header.completion_ranges >= sizeof(header) &&
           calendar_span<CalendarCompletionRange>(
               header.completion_ranges, uint64_t{header.boundary_count} + 1, header.source_bytes
           ) &&
           header.prefix_offset >= header.source_bytes && header.prefix_offset % 128 == 0 &&
           stride >= (uint64_t{header.completion_slots} * 2 + 1) * sizeof(uint32_t) &&
           calendar_span<uint8_t>(
               header.prefix_offset, uint64_t{stride} * PLATFORM_MAX_AICPU_THREADS, header.execution_bytes
           );
}

// Each invocation writes disjoint coherent GM ranges. Its owner publishes
// materialization only after relocating both the Graph and its ordinary tail.
inline bool relocate_calendar_completion(
    const CalendarHeader &header, PercounterCounter *counters, uint64_t task_count, uint32_t thread, uint32_t &cursor,
    uint32_t entry, uint32_t end, PercounterGraphProfile *profile = nullptr, uint8_t *execution = nullptr
) {
    if (header.completion_slots == 0) return true;
    if (thread >= PLATFORM_MAX_AICPU_THREADS || cursor > entry || entry >= end || end > header.boundary_count + 1 ||
        !calendar_completion_storage_valid(header))
        return false;
    const auto prefix_start = profile ? get_sys_cnt_aicpu() : 0;
    const auto *base = reinterpret_cast<const uint8_t *>(&header);
    if (!execution) execution = const_cast<uint8_t *>(base);
    auto *prefix = reinterpret_cast<uint32_t *>(
        execution + header.prefix_offset + uint64_t{thread} * calendar_prefix_stride(header.completion_slots)
    );
    auto &allocated = prefix[header.completion_slots];
    auto *free = prefix + header.completion_slots + 1;
    if (!cursor) std::fill_n(prefix, header.completion_slots + 1, 0U);
    const auto *ranges = reinterpret_cast<const CalendarCompletionRange *>(base + header.completion_ranges);
    const auto *notifications = reinterpret_cast<const uint64_t *>(base + header.notify_slots_offset);
    const auto *patches = reinterpret_cast<const CalendarOuterPatch *>(base + header.outer_patches);
    for (; cursor < end; ++cursor) {
        if (profile && cursor == entry) profile->prefix_ticks = get_sys_cnt_aicpu() - prefix_start;
        const auto &range = ranges[cursor];
        const bool bind = cursor >= entry;
        if (!range.chain_count) {
            if (range.use_count) return false;
            continue;
        }
        if (range.chain_count > header.completion_slots ||
            !calendar_span<CalendarChain>(range.chains, range.chain_count, header.source_bytes) ||
            !calendar_span<CalendarCompletionUse>(range.uses, range.use_count, header.source_bytes))
            return false;
        const auto *chains = reinterpret_cast<const CalendarChain *>(base + range.chains);
        const auto count = chains[range.chain_count - 1].end;
        const bool graph = cursor == entry;
        if ((header.split_chains || range.members) &&
            (!range.members || !calendar_span<CalendarChainMember>(range.members, count, header.source_bytes)))
            return false;
        if (bind && !graph && !range.members) return false;
        const auto *members = reinterpret_cast<const CalendarChainMember *>(base + range.members);

        uint32_t free_count = allocated;
        if (free_count > header.completion_slots) return false;
        for (uint32_t i = 0; i < free_count; ++i)
            free[i] = i;
        uint32_t first = 0;
        for (uint32_t i = 0; i < range.chain_count; ++i) {
            const auto &chain = chains[i];
            if (chain.end <= first || chain.end > count) return false;
            uint32_t slot = i;
            if (header.split_chains) {
                const auto &head = members[first];
                const uint32_t minimum = head.target + (head.defer_bit ? CALENDAR_DEFER_CREDIT : 0);
                uint32_t index = 0;
                while (index < free_count && !calendar_chain_fits(prefix[free[index]], minimum))
                    ++index;
                if (index < free_count) {
                    slot = free[index];
                    free[index] = free[--free_count];
                } else {
                    if (allocated >= header.completion_slots) return false;
                    slot = allocated++;
                }
            }
            const auto used = prefix[slot];
            if (!calendar_chain_fits(used, chain.demand)) return false;
            prefix[slot] = used + chain.demand;
            // The fast Graph path resolves targets in task order. Save only the
            // incoming base, not a pass over all members of every chain.
            if (graph && !header.split_chains) {
                free[i] = used;
            } else if (bind && (graph || slot != i || used)) {
                const uint64_t address = notifications[slot];
                const uint32_t add = used & CALENDAR_COUNT_MASK;
                for (uint32_t j = first; j < chain.end; ++j) {
                    const auto &member = members[j];
                    const uint64_t id = uint64_t{range.task_base} + member.task;
                    if (id >= task_count || member.target == 0) return false;
                    const uint32_t target = member.target;
                    if (target > (chain.demand & CALENDAR_COUNT_MASK)) return false;
                    uint32_t bit = 0;
                    if (member.defer_bit) {
                        const uint32_t local = __builtin_ctz(member.defer_bit);
                        if (local < 24) return false;
                        const uint32_t shifted = local + (used >> 24);
                        if (shifted >= 32) return false;
                        bit = uint32_t{1} << shifted;
                    }
                    auto &counter = counters[id];
                    counter.completion_notify_address = address;
                    counter.completion_notify_target = add + target;
                    counter.calendar_defer_bit = bit;
                    if (graph || slot == i) continue;
                    if (!header.outer_patches ||
                        !calendar_span<CalendarOuterPatch>(header.outer_patches, id + 1, header.source_bytes))
                        return false;
                    const auto &patch = patches[id];
                    for (uint32_t offset : patch.dispatch_offsets) {
                        if (!offset) continue;
                        for (uint32_t r = 0; r < CALENDAR_DISPATCH_REPLICAS; ++r) {
                            const uint64_t at = offset + uint64_t{r} * header.replica_stride;
                            if (!calendar_span<CalendarDispatch>(at, 1, header.graph_output_end)) return false;
                            auto *dispatch = reinterpret_cast<CalendarDispatch *>(execution + at);
                            dispatch->done_add_cmd = a5_soc_sram_add_address(address);
                        }
                    }
                }
            }
            first = chain.end;
        }
        if (!bind || !cursor || graph) continue;
        const auto *uses = reinterpret_cast<const CalendarCompletionUse *>(base + range.uses);
        for (uint32_t i = 0; i < range.use_count; ++i) {
            const auto &use = uses[i];
            if (use.task >= task_count) return false;
            const auto &counter = counters[use.task];
            const auto bit = counter.calendar_defer_bit;
            const uint64_t address = counter.completion_notify_address;
            CalendarWait wait{address | CALENDAR_WAIT_NOTIFY, counter.completion_notify_target};
            if (bit) {
                wait.read_cmd = address | CALENDAR_WAIT_DEFER;
                wait.target |= (uint64_t{use.task} << 32) | (static_cast<uint64_t>(__builtin_ctz(bit)) << 24);
            }
            const auto copies = (use.offset & 1) ? CALENDAR_DISPATCH_REPLICAS : 1U;
            uint64_t first_offset = use.offset & ~1U;
            if (use.offset & 1) {
                if (first_offset < header.outer_bindings || first_offset - header.outer_bindings >= header.outer_stride)
                    return false;
                first_offset += header.dispatch_offset - header.outer_bindings;
            }
            for (uint32_t r = 0; r < copies; ++r) {
                const uint64_t at = first_offset + uint64_t{r} * range.replica_stride;
                if (!calendar_span<CalendarWait>(at, 1, header.graph_output_end)) return false;
                auto *dest = reinterpret_cast<CalendarWait *>(execution + at);
                *dest = wait;
            }
        }
    }
    if (profile) profile->completion_relocate_ticks = get_sys_cnt_aicpu() - prefix_start - profile->prefix_ticks;
    return true;
}

}  // namespace simpler::percounter
