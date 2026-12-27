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

#include "aicpu/cache_maintenance.h"
#include "calendar_relocate.h"
#include "scheduler/argument_metadata.h"
#include "scheduler/argument_replicas.h"

namespace simpler::percounter {

inline const CalendarGraphBinding &calendar_graph_binding(const CalendarHeader &h, uint32_t rank) {
    return reinterpret_cast<const CalendarGraphBinding *>(reinterpret_cast<const uint8_t *>(&h) + h.patch_offset)[rank];
}

inline bool calendar_binding_storage_valid(const CalendarHeader &h, const PercounterControl &control) {
    return h.patch_offset >= sizeof(h) &&
           calendar_span<CalendarGraphBinding>(h.patch_offset, control.graph_invocation_count, h.source_bytes) &&
           h.dispatch_offset >= h.source_bytes && !(h.dispatch_offset % alignof(CalendarDispatchLine)) &&
           h.replica_stride && !(h.replica_stride % alignof(CalendarDispatchLine)) &&
           h.outer_stride <= h.replica_stride && !(h.outer_stride % alignof(CalendarDispatchLine)) &&
           h.graph_output_end <= h.execution_bytes &&
           calendar_span<uint8_t>(
               h.dispatch_offset, uint64_t{h.replica_stride} * CALENDAR_DISPATCH_REPLICAS, h.graph_output_end
           ) &&
           (!h.outer_stride ||
            (h.outer_bindings >= sizeof(h) &&
             calendar_span<uint8_t>(
                 h.outer_bindings, uint64_t{h.outer_stride} * CALENDAR_DISPATCH_REPLICAS, h.source_bytes
             ))) &&
           (!h.outer_patches ||
            calendar_span<CalendarOuterPatch>(h.outer_patches, control.table_task_count, h.source_bytes)) &&
           calendar_span<PercounterCounter>(control.counters_offset, control.task_count, control.calendar_offset);
}

// Validate disjoint output intervals in execution order, before any owner can write them.
inline bool prepare_calendar_bindings(
    PercounterControl &control, const CalendarHeader &h, const PercounterGraphInvocation *invocations,
    const uint32_t *order, uint64_t scheduled
) {
    if (!calendar_binding_storage_valid(h, control)) return false;
    const auto *base = reinterpret_cast<const uint8_t *>(&h);
    cache_invalidate_range(base + h.patch_offset, control.graph_invocation_count * sizeof(CalendarGraphBinding));
    const auto origin = reinterpret_cast<uint64_t>(&control);
    uint64_t argument_end = control.calendar_offset + h.execution_bytes;
    for (uint64_t rank = 0; rank < control.graph_invocation_count; ++rank) {
        const auto &g = calendar_graph_binding(h, rank);
        if (!g.argument_bytes) continue;
        if (g.argument_base < origin || g.argument_base - origin < argument_end || g.argument_base % 128 ||
            !calendar_span<uint8_t>(g.argument_base - origin, g.argument_bytes, control.image_bytes))
            return false;
        argument_end = g.argument_base - origin + g.argument_bytes;
    }
    uint64_t next_binding = uint64_t{h.dispatch_offset} + h.outer_stride;
    uint64_t next_aux = uint64_t{h.dispatch_offset} + uint64_t{h.replica_stride} * CALENDAR_DISPATCH_REPLICAS;
    uint64_t next_fanin = h.completion_slots;
    for (uint64_t step = 0; step < scheduled; ++step) {
        const auto rank = order[step];
        const auto &g = calendar_graph_binding(h, rank);
        const auto &inv = invocations[rank];
        if (!g.task_count || g.task_count != inv.task_count || g.tasks < sizeof(h) ||
            !calendar_span<CalendarGraphTask>(g.tasks, g.task_count, h.source_bytes) ||
            (g.wait_count && g.waits < sizeof(h)) || (g.exit_count && g.exits < sizeof(h)) ||
            !calendar_span<CalendarGraphWait>(g.waits, g.wait_count, h.source_bytes) ||
            !calendar_span<uint32_t>(g.exits, g.exit_count, h.source_bytes) || g.bindings < next_binding ||
            g.bindings % alignof(CalendarDispatchLine) || !g.binding_count || g.auxiliary < next_aux ||
            g.auxiliary % alignof(CalendarWait) || uint64_t{g.exit_count} * sizeof(CalendarWait) > g.auxiliary_bytes ||
            g.fanin_base < next_fanin)
            return false;
        next_binding = g.bindings + uint64_t{g.binding_count} * sizeof(CalendarDispatch);
        next_aux = uint64_t{g.auxiliary} + g.auxiliary_bytes;
        next_fanin = uint64_t{g.fanin_base} + g.fanin_count;
        if (next_binding > uint64_t{h.dispatch_offset} + h.replica_stride || next_aux > h.graph_output_end ||
            next_fanin >= h.notify_slots_count)
            return false;
    }
    if (h.outer_stride) {
        auto *execution = calendar_execution_at(&control);
        cache_invalidate_range(base + h.outer_bindings, uint64_t{h.outer_stride} * CALENDAR_DISPATCH_REPLICAS);
        for (uint32_t r = 0; r < CALENDAR_DISPATCH_REPLICAS; ++r) {
            auto *out = execution + h.dispatch_offset + r * h.replica_stride;
            std::memcpy(out, base + h.outer_bindings + r * h.outer_stride, h.outer_stride);
            cache_flush_range(out, h.outer_stride);
        }
    }
    return true;
}

struct CalendarGraphWriter {
    const CalendarHeader &header;
    const CalendarGraphBinding &graph;
    uint8_t *execution;
    PercounterCounter *counters;
    uint32_t task_base;
    const uint32_t *incoming;
    uint64_t copied{};

    const uint8_t *source() const { return reinterpret_cast<const uint8_t *>(&header); }

    const CalendarGraphTask &task(uint32_t local) const {
        return reinterpret_cast<const CalendarGraphTask *>(source() + graph.tasks)[local];
    }

    const uint64_t *notifications() const {
        return reinterpret_cast<const uint64_t *>(source() + header.notify_slots_offset);
    }

    bool init_counter(const CalendarGraphTask &t, uint32_t local) const {
        auto &c = counters[local];
        if (t.slot == UINT32_MAX) return !t.fused;
        if (t.fused) {
            if (t.slot >= graph.fanin_count) return false;
            c.completion_notify_address = notifications()[graph.fanin_base + t.slot];
            c.completion_notify_target = t.target;
            c.calendar_defer_bit = t.defer_bit;
        } else if (!header.split_chains) {
            if (!incoming || t.slot >= header.completion_slots) return false;
            const uint32_t used = incoming[t.slot];
            if (t.target > CALENDAR_COUNT_MASK - (used & CALENDAR_COUNT_MASK) ||
                (t.defer_bit && (used >> 24) >= 32u - __builtin_ctz(t.defer_bit)))
                return false;
            c.completion_notify_address = notifications()[t.slot];
            c.completion_notify_target = (used & CALENDAR_COUNT_MASK) + t.target;
            c.calendar_defer_bit = t.defer_bit ? t.defer_bit << (used >> 24) : 0;
        }
        return c.completion_notify_address != 0 && c.completion_notify_target != 0;
    }

    bool completion_wait(uint32_t producer, CalendarWait &out) const {
        const auto &c = counters[producer];
        if (!c.completion_notify_address) return false;
        const uint32_t bit = c.calendar_defer_bit;
        out = {
            c.completion_notify_address | (bit ? CALENDAR_WAIT_DEFER : CALENDAR_WAIT_NOTIFY), c.completion_notify_target
        };
        if (bit)
            out.target |= (uint64_t{task_base + producer} << 32) | (static_cast<uint64_t>(__builtin_ctz(bit)) << 24);
        return true;
    }

    bool resolve_wait(const CalendarGraphWait &w, uint32_t local, CalendarWait &out) const {
        switch (w.kind) {
        case CalendarWaitKind::FANIN:
        case CalendarWaitKind::FUSED_FANIN:
            if (w.index >= graph.fanin_count) return false;
            out = {
                notifications()[graph.fanin_base + w.index] |
                    (w.kind == CalendarWaitKind::FANIN ? CALENDAR_WAIT_NOTIFY : CALENDAR_WAIT_FUSED_FANIN),
                w.target
            };
            return true;
        case CalendarWaitKind::BARRIER_DEFER:
            if (w.index >= local || !w.target || w.target > CALENDAR_COUNT_MASK) return false;
            out = {CALENDAR_WAIT_GM_TARGET, (uint64_t{task_base + w.index} << 32) | w.target};
            return true;
        case CalendarWaitKind::COMPLETION:
        case CalendarWaitKind::FUSED_PRODUCER:
            return w.index < local && completion_wait(w.index, out);
        }
        return false;
    }

    bool write_waits(uint32_t local, uint32_t first, uint32_t count, uint32_t offset) const {
        if (!count) return true;
        if (!calendar_span<CalendarWait>(offset, count, graph.auxiliary_bytes)) return false;
        const auto *waits = reinterpret_cast<const CalendarGraphWait *>(source() + graph.waits);
        auto *out = reinterpret_cast<CalendarWait *>(execution + graph.auxiliary + offset);
        for (uint32_t i = 0; i < count; ++i)
            if (!resolve_wait(waits[first + i], local, out[i])) return false;
        return true;
    }

    bool write_exits() const {
        const auto *exits = reinterpret_cast<const uint32_t *>(source() + graph.exits);
        auto *out = reinterpret_cast<CalendarWait *>(execution + graph.auxiliary);
        for (uint32_t i = 0; i < graph.exit_count; ++i) {
            if (exits[i] >= graph.task_count || !completion_wait(exits[i], out[i])) return false;
        }
        return copied == graph.argument_bytes;
    }

    // Generate the final four records at their actual addresses. No per-task patch table.
    template <typename ResolveKernel>
    bool write_task(
        uint32_t local, uint64_t predicate, uint64_t original, uint64_t copies, CalendarArgumentPrefetch prefetch,
        ResolveKernel resolve
    ) const {
        const auto &t = task(local);
        if (!init_counter(t, local) || !calendar_span<CalendarExecutionExtra>(t.extra, 1, graph.auxiliary_bytes) ||
            uint64_t{t.first_wait} + t.wait_count + t.barrier_count > graph.wait_count)
            return false;
        CalendarWait inlined{};
        if (t.inline_wait) {
            if (t.wait_count != 1 ||
                !resolve_wait(
                    reinterpret_cast<const CalendarGraphWait *>(source() + graph.waits)[t.first_wait], local, inlined
                ))
                return false;
        } else if (!write_waits(local, t.first_wait, t.wait_count, t.waits)) return false;
        if (!write_waits(local, t.first_wait + t.wait_count, t.barrier_count, t.barrier_waits)) return false;
        const uint32_t id = task_base + local;
        const uint32_t extra_offset = graph.auxiliary + t.extra;
        auto *extra = reinterpret_cast<CalendarExecutionExtra *>(execution + extra_offset);
        *extra = {
            id,
            t.timing_slot,
            t.predicate ? predicate : 0,
            t.barrier_count ? graph.auxiliary + t.barrier_waits : 0,
            t.barrier_count,
            t.may_defer,
            t.predicate == 2
        };
        const auto &counter = counters[local];
        const auto done =
            counter.completion_notify_address ? a5_soc_sram_add_address(counter.completion_notify_address) : 0;
        const auto word = calendar_argument_prefetch_word(prefetch);
        const uint64_t copy_bytes = prefetch.tensor_bytes + sizeof(DispatchPayload);
        prefetch.tensor_distance = prefetch.tensor_bytes;
        const auto copy_word = calendar_argument_prefetch_word(prefetch);
        for (uint32_t role = 0; role < PLATFORM_CORES_PER_BLOCKDIM; ++role) {
            const auto index = t.bindings[role];
            if (index == UINT32_MAX) continue;
            if (index >= graph.binding_count) return false;
            uint32_t kernel = 0;
            uint64_t entry = 0;
            if (!resolve(role, kernel, entry)) return false;
            const uint32_t binding = graph.bindings + index * sizeof(CalendarDispatch);
            for (uint32_t r = 0; r < CALENDAR_DISPATCH_REPLICAS; ++r) {
                const uint32_t offset = binding + r * header.replica_stride;
                auto *out = reinterpret_cast<CalendarDispatch *>(execution + offset);
                out->kernel_entry = entry;
                out->args_address = r && copies ? copies + (r - 1) * copy_bytes : original;
                out->done_add_cmd = done;
                out->waits_offset = t.inline_wait ? offset + offsetof(CalendarDispatch, inline_wait) :
                                                    (t.wait_count ? graph.auxiliary + t.waits : 0);
                out->extra_offset = extra_offset;
                out->prefetch_word = r && copies ? copy_word : word;
                out->profile_task_id = id;
                out->kernel_id = kernel;
                out->inline_wait = inlined;
            }
        }
        return true;
    }
};

}  // namespace simpler::percounter
