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

// Fast 128-bit 4-lane avalanche hash over the little-endian calendar wire representation.
// Processes 32 bytes per iteration to keep Host bind overhead under ~50 us on large calendars.
class CalendarRecipeHash {
public:
    CalendarRecipeHash() = default;

    void append(const void *data, size_t size) {
        const auto *source = static_cast<const uint8_t *>(data);
        bytes_ += size;
        if (used_ != 0) {
            const size_t take = std::min(size, sizeof(tail_) - used_);
            std::memcpy(tail_ + used_, source, take);
            used_ += take;
            source += take;
            size -= take;
            if (used_ == sizeof(tail_)) {
                absorb_block(tail_);
                used_ = 0;
            }
        }
        while (size >= sizeof(tail_)) {
            absorb_block(source);
            source += sizeof(tail_);
            size -= sizeof(tail_);
        }
        if (size != 0) {
            std::memcpy(tail_, source, size);
            used_ = size;
        }
    }

    void finish(uint64_t (&digest)[2]) {
        if (used_ != 0) {
            std::memset(tail_ + used_, 0, sizeof(tail_) - used_);
            absorb_block(tail_);
            used_ = 0;
        }
        uint64_t lo = mix64(s0_ ^ bytes_ ^ 0x9e3779b97f4a7c15ULL);
        uint64_t hi = mix64(s1_ ^ (bytes_ * 0xbf58476d1ce4e5b9ULL) ^ 0x243f6a8885a308d3ULL);
        lo = mix64(lo ^ rotl(s2_, 17) ^ s3_);
        hi = mix64(hi ^ rotl(s3_, 29) ^ s2_);
        lo = mix64(lo ^ hi);
        hi = mix64(hi ^ rotl(lo, 31));
        digest[0] = lo;
        digest[1] = hi;
    }

private:
    static constexpr uint64_t kMul0 = 0x9e3779b185ebca87ULL;
    static constexpr uint64_t kMul1 = 0xc2b2ae3d27d4eb4fULL;
    static constexpr uint64_t kMul2 = 0x165667b19e3779f9ULL;
    static constexpr uint64_t kMul3 = 0x85ebca77c2b2ae63ULL;

    uint64_t s0_{0x243f6a8885a308d3ULL};
    uint64_t s1_{0x13198a2e03707344ULL};
    uint64_t s2_{0xa4093822299f31d0ULL};
    uint64_t s3_{0x082efa98ec4e6c89ULL};
    uint64_t bytes_{0};
    uint8_t tail_[32]{};
    size_t used_{0};

    static inline uint64_t rotl(uint64_t v, unsigned bits) { return (v << bits) | (v >> (64 - bits)); }

    static inline uint64_t mix64(uint64_t v) {
        v ^= v >> 30;
        v *= 0xbf58476d1ce4e5b9ULL;
        v ^= v >> 27;
        v *= 0x94d049bb133111ebULL;
        return v ^ (v >> 31);
    }

    static inline uint64_t load_le64(const uint8_t *p) {
        uint64_t v;
        std::memcpy(&v, p, sizeof(v));
        return v;
    }

    inline void absorb_block(const uint8_t *p) {
        s0_ = rotl(s0_ ^ (load_le64(p + 0) * kMul0), 27) * kMul1;
        s1_ = rotl(s1_ ^ (load_le64(p + 8) * kMul1), 31) * kMul2;
        s2_ = rotl(s2_ ^ (load_le64(p + 16) * kMul2), 29) * kMul3;
        s3_ = rotl(s3_ ^ (load_le64(p + 24) * kMul3), 33) * kMul0;
        s0_ ^= s2_ >> 19;
        s1_ ^= s3_ >> 23;
        s2_ ^= s1_ >> 17;
        s3_ ^= s0_ >> 21;
    }
};

void stamp_calendar_row_recipe(RangeCalendarImage &image, CalendarRangeHeader &header) {
    CalendarRecipeHash hash;
    const uint32_t layout[]{header.source_bytes,        header.execution_bytes, header.worker_count,
                            header.boundary_count,      header.range_count,     header.lanes_offset,
                            header.worker_index_offset, header.range_offset,    header.sample_index_offset};
    hash.append(layout, sizeof(layout));
    const auto *source = image.bytes.data();
    hash.append(source + header.lanes_offset, header.worker_count * sizeof(CalendarLane));
    hash.append(source + header.worker_index_offset, (header.worker_count + 1) * sizeof(uint32_t));
    hash.append(source + header.range_offset, header.range_count * sizeof(CalendarRange));
    for (uint32_t i = 0; i < header.range_count; ++i) {
        const auto range = image.load<CalendarRange>(header.range_offset + i * sizeof(CalendarRange));
        hash.append(source + range.rows_offset, range.row_count * sizeof(CalendarExecutionRow));
    }
    if (header.sample_index_offset != 0)
        hash.append(source + header.sample_index_offset, header.range_count * sizeof(uint32_t));
    hash.finish(header.row_recipe_hash);
    image.store(0, header);
}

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
    if (header.boundary_count != 0) {
        if (notifications.empty() || uint64_t{header.boundary_count} + header.worker_count > CALENDAR_COUNT_MASK)
            return false;
        header.progress_notify = notifications.back();
        image.store(0, header);
    }
    auto *counters = region_at<PercounterCounter>(host, layout.counters_offset);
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
            image.store(patch.offset, range_completion_wait(counters[patch.index], patch.index));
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
            if (slot >= notifications.size()) return false;
            image.store(patch.offset, CalendarWait{notifications[slot] | CALENDAR_WAIT_NOTIFY, patch.target});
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
    // Stamp the immutable row-assembly recipe (final rows reference exit waits by offset/count only).
    if (header.boundary_count != 0) stamp_calendar_row_recipe(image, header);
    return true;
}

}  // namespace simpler::percounter
