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
#include <atomic>
#include <cstdint>
#include <cstring>
#include "common/launch_entry_args.h"

// A view owns the validated header, never the RTS allocation. Its source remains
// borrowed until native completion; consumers wait for maintenance and repair.
struct HbgExecutionImageView {
    HbgExecutionImage image{};
    const unsigned char *source{nullptr};
    void *target{nullptr};

    template <typename Invalidate>
    int32_t prepare(const void *packet, size_t packet_bytes, Invalidate invalidate) {
        image = {};
        source = nullptr;
        target = nullptr;
        if (packet == nullptr) return packet_bytes == 0 ? 0 : -1;
        if (packet_bytes < sizeof(image) || packet_bytes > UINT32_MAX ||
            reinterpret_cast<uintptr_t>(packet) > UINTPTR_MAX - packet_bytes - 63)
            return -1;
        invalidate(packet, sizeof(image));
        std::memcpy(&image, packet, sizeof(image));
        if (image.working_address == 0 || image.bytes == 0 || image.bytes > packet_bytes - sizeof(image) ||
            image.mutable_prefix_bytes > image.bytes ||
            image.reference_count > (packet_bytes - sizeof(image) - image.bytes) / sizeof(HbgImageReference) ||
            sizeof(image) + image.bytes + image.reference_count * sizeof(HbgImageReference) != packet_bytes)
            return -1;
        const auto *data = static_cast<const unsigned char *>(packet) + sizeof(image);
        if (image.reference_count != 0 && reinterpret_cast<uintptr_t>(data) % HBG_IMAGE_ALIGNMENT != 0) return -1;
        source = data;
        target = reinterpret_cast<void *>(image.working_address);
        return 0;
    }
    size_t maintained_bytes() const { return image.bytes + image.reference_count * sizeof(HbgImageReference); }

    template <typename Invalidate, typename Flush>
    int32_t finish(Invalidate invalidate, Flush flush) const {
        if (source == nullptr) return 0;
        if (image.mutable_prefix_bytes != 0) {
            std::memcpy(target, source, image.mutable_prefix_bytes);
            flush(target, image.mutable_prefix_bytes);
        }
        const auto *references = source + image.bytes;
        for (size_t i = 0; i < image.reference_count; ++i) {
            HbgImageReference ref{};
            std::memcpy(&ref, references + i * sizeof(ref), sizeof(ref));
            if (ref.device_field_address == 0 || ref.device_field_address % alignof(uint64_t) != 0 ||
                ref.image_offset >= image.bytes)
                return -1;
            auto *field = reinterpret_cast<uint64_t *>(ref.device_field_address);
            invalidate(field, sizeof(*field));
            *field = reinterpret_cast<uint64_t>(source + ref.image_offset);
            flush(field, sizeof(*field));
        }
        return 0;
    }
};

template <typename Invalidate, typename Flush>
int32_t restore_hbg_execution_image(const void *packet, size_t packet_bytes, Invalidate invalidate, Flush flush) {
    HbgExecutionImageView view;
    const int32_t rc = view.prepare(packet, packet_bytes, invalidate);
    if (rc != 0 || view.source == nullptr) return rc;
    invalidate(view.source, view.maintained_bytes());
    return view.finish(invalidate, flush);
}

// Check the direct Calendar image against the runtime descriptor before
// writing the shared header. Empty submissions have no task reference.
template <typename Invalidate>
bool valid_calendar_launch_image(
    const void *packet, size_t bytes, const void *working, uint64_t image_bytes, Invalidate invalidate
) {
    HbgExecutionImageView view;
    if (view.prepare(packet, bytes, invalidate) != 0 || view.source == nullptr || view.target != working ||
        view.image.bytes != image_bytes || view.image.mutable_prefix_bytes != HBG_SNAPSHOT_HEADER_BYTES ||
        view.image.reference_count != 1 || image_bytes <= HBG_SNAPSHOT_HEADER_BYTES)
        return false;
    HbgImageReference ref{};
    invalidate(view.source + image_bytes, sizeof(ref));
    std::memcpy(&ref, view.source + image_bytes, sizeof(ref));
    return ref.image_offset == HBG_SNAPSHOT_HEADER_BYTES && ref.device_field_address >= view.image.working_address &&
           ref.device_field_address - view.image.working_address <= HBG_SNAPSHOT_HEADER_BYTES - sizeof(uint64_t);
}

// Calendar readers maintain the immutable tail on their own cores. The AICPU
// initializer reads the working prefix and the reference records after that tail.
template <typename Invalidate, typename Flush>
int32_t restore_calendar_execution_image(const void *packet, size_t packet_bytes, Invalidate invalidate, Flush flush) {
    HbgExecutionImageView view;
    const int32_t rc = view.prepare(packet, packet_bytes, invalidate);
    if (rc != 0 || view.source == nullptr) return rc;
    if (view.image.mutable_prefix_bytes != 0) invalidate(view.source, view.image.mutable_prefix_bytes);
    if (view.image.reference_count != 0)
        invalidate(view.source + view.image.bytes, view.image.reference_count * sizeof(HbgImageReference));
    return view.finish(invalidate, flush);
}

// prepare runs once under native admission. Exactly the admitted survivors call
// restore, once each, before reading any image data. Invocations cannot overlap.
// Each invalidate callback must complete its own cache maintenance before return.
class ParallelHbgExecutionImage {
public:
    template <typename Invalidate>
    int32_t prepare(const void *packet, size_t bytes, Invalidate invalidate) {
        arrived_.store(0, std::memory_order_relaxed);
        ready_.store(false, std::memory_order_relaxed);
        status_ = view_.prepare(packet, bytes, invalidate);
        return status_;
    }

    template <typename Invalidate, typename Flush>
    int32_t restore(int32_t index, int32_t count, Invalidate invalidate, Flush flush) {
        // The gate guarantees a dense [0,count) cohort. Cache-line boundaries
        // preserve exactly the serial operation's aligned address set, including
        // a partially occupied last line. Empty slices still join the barrier.
        if (view_.source != nullptr) {
            constexpr uintptr_t line = 64;
            const uintptr_t lo = reinterpret_cast<uintptr_t>(view_.source) & ~(line - 1);
            const uintptr_t hi =
                (reinterpret_cast<uintptr_t>(view_.source) + view_.maintained_bytes() + line - 1) & ~(line - 1);
            const uintptr_t lines = (hi - lo) / line;
            const uintptr_t begin = lo + (lines * index / count) * line;
            const uintptr_t end = lo + (lines * (index + 1) / count) * line;
            if (begin != end) invalidate(reinterpret_cast<const void *>(begin), end - begin);
        }
        arrived_.fetch_add(1, std::memory_order_acq_rel);
        if (index == count - 1) {
            while (arrived_.load(std::memory_order_acquire) != count) {}
            status_ = view_.finish(invalidate, flush);
            ready_.store(true, std::memory_order_release);
        } else {
            while (!ready_.load(std::memory_order_acquire)) {}
        }
        return status_;
    }

private:
    HbgExecutionImageView view_;
    std::atomic<int32_t> arrived_{0};
    std::atomic<bool> ready_{false};
    int32_t status_{0};
};
