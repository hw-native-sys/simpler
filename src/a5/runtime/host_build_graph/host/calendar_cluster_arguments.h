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

#include <new>

#include "calendar_image.h"
#include "image/image_pack.h"

namespace simpler::percounter {

// Store the frozen descriptors and argument table together on whole A5 L2 lines.
// The per-role certificate fixes the exact length of the descriptor-pointer prefix.
struct alignas(128) CalendarArgumentLine {
    std::byte bytes[128];
};
static_assert(sizeof(simpler::hbg::Tensor) == sizeof(CalendarArgumentLine));
static_assert(sizeof(DispatchPayload) % sizeof(CalendarArgumentLine) == 0);

inline bool
candidate_for_cluster_arguments(uint8_t mask, uint32_t blocks, bool predicate, int32_t tensors, int32_t scalars) {
    return mask == 7 && blocks >= 8 && !predicate && tensors > 0 && tensors <= MAX_TENSOR_ARGS && scalars >= 0 &&
           scalars <= MAX_SCALAR_ARGS;
}

inline bool plan_cluster_arguments(RangeCalendarImage &image, const std::vector<uint8_t> &tensor_counts) {
    for (auto &binding : image.cluster_bindings) {
        const uint32_t tensors = tensor_counts[binding.task];
        if (tensors != 0) {
            binding.arguments_offset =
                image.allocate<CalendarArgumentLine>(tensors + sizeof(DispatchPayload) / sizeof(CalendarArgumentLine));
            if (binding.arguments_offset == 0) return false;
        }
    }
    return true;
}

inline bool overlaps_calendar_storage(uint64_t addr, uint64_t bytes, uint64_t base, uint64_t size) {
    if (!bytes || !size) return false;
    return addr >= base ? addr - base < size : base - addr < bytes;
}

inline bool calendar_arguments_overlap(
    const RangeCalendarImage &image, const void *sm, const sm_layout::SegmentOffsets &segments, uint64_t device_sm,
    uint64_t sm_bytes, uint64_t state, uint64_t state_bytes
) {
    // Argument-vector and descriptor pointers belong to this submission. Never distribute
    // a snapshot when a user tensor can write into either scheduler-owned allocation.
    for (size_t task = 0; task < image.completion.tasks.size(); ++task) {
        const auto &payload = task_image::payload(sm, segments, task);
        for (int32_t i = 0; i < payload.tensor_count; ++i) {
            const auto &buffer = payload.tensor_data()[i].buffer;
            if (overlaps_calendar_storage(buffer.addr, buffer.size, device_sm, sm_bytes) ||
                overlaps_calendar_storage(buffer.addr, buffer.size, state, state_bytes))
                return true;
        }
    }
    return false;
}

// Optional replicas only rewrite wire bytes and append dispatch patches. The
// canonical wire remains available for allocation and scheduler-alias fallback.
class ClusterArgumentsPlan {
public:
    explicit ClusterArgumentsPlan(RangeCalendarImage &image) :
        image_(image),
        ordinary_dispatch_count_(image.dispatches.size()) {}

    void prepare(const std::vector<uint8_t> &tensor_counts, uint32_t clusters) {
        if (std::none_of(tensor_counts.begin(), tensor_counts.end(), [](uint8_t count) {
                return count != 0;
            }))
            return;
        try {
            ordinary_bytes_ = image_.bytes;
            if (!distribute_frozen_mix_dispatches(image_, tensor_counts, clusters) ||
                !plan_cluster_arguments(image_, tensor_counts))
                restore();
        } catch (const std::bad_alloc &) {
            restore();
        }
    }

    void restore() noexcept {
        if (ordinary_bytes_.empty()) return;
        image_.bytes.swap(ordinary_bytes_);
        image_.dispatches.resize(ordinary_dispatch_count_);
        image_.cluster_bindings.clear();
        std::vector<std::byte>().swap(ordinary_bytes_);
    }

    bool restore_if_overlapping(
        const void *sm, const sm_layout::SegmentOffsets &segments, uint64_t device_sm, uint64_t sm_bytes,
        uint64_t state, uint64_t state_bytes
    ) {
        if (image_.cluster_bindings.empty() ||
            !calendar_arguments_overlap(image_, sm, segments, device_sm, sm_bytes, state, state_bytes))
            return false;
        restore();
        return true;
    }

private:
    RangeCalendarImage &image_;
    const size_t ordinary_dispatch_count_;
    std::vector<std::byte> ordinary_bytes_;
};

inline void bind_cluster_arguments(
    RangeCalendarImage &image, const void *sm, const sm_layout::SegmentOffsets &segments, uint64_t state,
    uint64_t calendar_offset
) {
    if (image.cluster_bindings.empty()) return;
    const auto *tables = static_cast<const std::byte *>(sm) + segments.scalar_pool;
    for (const auto &binding : image.cluster_bindings) {
        if (!binding.arguments_offset) continue;
        const uint64_t descriptor_va = state + calendar_offset + binding.arguments_offset;
        const auto &source = task_image::payload(sm, segments, binding.task);
        const size_t descriptor_bytes = source.tensor_count * sizeof(simpler::hbg::Tensor);
        std::memcpy(image.bytes.data() + binding.arguments_offset, source.tensor_data(), descriptor_bytes);
        DispatchPayload payload;
        std::memcpy(&payload, tables + binding.task * sizeof(DispatchPayload), sizeof(payload));
        for (int32_t i = 0; i < source.tensor_count; ++i)
            payload.args[i] = descriptor_va + i * sizeof(simpler::hbg::Tensor);
        image.store(binding.arguments_offset + static_cast<uint32_t>(descriptor_bytes), payload);
        const uint64_t arguments = calendar_encode_tensor_hint(descriptor_va + descriptor_bytes, descriptor_va);
        for (uint32_t role = 0; role < PLATFORM_CORES_PER_BLOCKDIM; ++role) {
            const uint32_t offset = binding.roles_offset + role * sizeof(CalendarDispatch);
            auto dispatch = image.load<CalendarDispatch>(offset);
            if (dispatch.kernel_entry == 0) continue;
            dispatch.args_address = arguments;
            image.store(offset, dispatch);
        }
    }
}

}  // namespace simpler::percounter
