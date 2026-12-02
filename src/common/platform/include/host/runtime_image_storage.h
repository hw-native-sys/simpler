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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include "common/launch_entry_args.h"
#include "host/aligned_image_storage.h"

struct RuntimeImagePacketLayout {
    size_t descriptor_offset{0};
    size_t image_offset{0};
    size_t data_offset{0};
    size_t image_section_bytes{0};
    size_t packet_bytes{0};

    static bool make(
        size_t prefix_bytes, size_t descriptor_bytes, size_t alignment, size_t image_bytes, size_t references,
        RuntimeImagePacketLayout &out
    ) {
        if (alignment == 0 || alignment > UINT32_MAX || prefix_bytes > UINT32_MAX - alignment ||
            descriptor_bytes > UINT32_MAX)
            return false;
        RuntimeImagePacketLayout next{};
        next.descriptor_offset = (prefix_bytes + alignment - 1) / alignment * alignment;
        if (descriptor_bytes > UINT32_MAX - next.descriptor_offset) return false;
        next.packet_bytes = next.descriptor_offset + descriptor_bytes;
        if (image_bytes != 0) {
            const uint64_t offset = hbg_execution_image_offset(next.packet_bytes);
            if (offset > UINT32_MAX - sizeof(HbgExecutionImage)) return false;
            next.image_offset = static_cast<size_t>(offset);
            next.data_offset = next.image_offset + sizeof(HbgExecutionImage);
            if (image_bytes > UINT32_MAX - next.data_offset) return false;
            next.packet_bytes = next.data_offset + image_bytes;
            if (references > (UINT32_MAX - next.packet_bytes) / sizeof(HbgImageReference)) return false;
            next.packet_bytes += references * sizeof(HbgImageReference);
            next.image_section_bytes = next.packet_bytes - next.image_offset;
            if (references != 0)
                next.packet_bytes = std::max<size_t>(next.packet_bytes, HBG_DIRECT_IMAGE_MIN_PACKET_BYTES);
        } else if (references != 0) return false;
        out = next;
        return true;
    }
};

struct RuntimeImageStorage : AlignedImageStorage {
    std::byte *packet_base{nullptr};
    RuntimeImagePacketLayout packet_layout{};
    size_t image_bytes{0};

    int acquire(size_t bytes, size_t alignment, void **out) {
        packet_base = nullptr;
        packet_layout = {};
        image_bytes = 0;
        return AlignedImageStorage::acquire(bytes, alignment, out);
    }

    bool holds_image(const void *source, size_t bytes) const {
        if (packet_base == nullptr || bytes != image_bytes) return false;
        const auto raw = reinterpret_cast<uintptr_t>(storage.get());
        const auto base = reinterpret_cast<uintptr_t>(packet_base);
        if (raw == 0 || base < raw || base - raw > capacity || packet_layout.packet_bytes > capacity - (base - raw) ||
            packet_layout.data_offset > packet_layout.packet_bytes ||
            bytes > packet_layout.packet_bytes - packet_layout.data_offset)
            return false;
        return source == packet_base + packet_layout.data_offset;
    }

    bool holds_packet(const RuntimeImagePacketLayout &layout, const void *source, size_t bytes) const {
        if (packet_layout.descriptor_offset != layout.descriptor_offset ||
            packet_layout.image_offset != layout.image_offset || packet_layout.data_offset != layout.data_offset ||
            packet_layout.image_section_bytes != layout.image_section_bytes ||
            packet_layout.packet_bytes != layout.packet_bytes)
            return false;
        return holds_image(source, bytes);
    }
};
