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

#include "callable.h"
#include "host_log.h"
#include "utils/fnv1a_64.h"

struct CallableUploadPlacement {
    uint64_t alloc_base;
    uint64_t chip_dev;
    size_t alloc_bytes;
    size_t upload_bytes;
    size_t block_align;
};

// image is the patched host source of a completed H2D, not the caller's
// unresolved ChipCallable. No device pointer is dereferenced here.
inline void log_callable_image(
    int device_id, const void *runner, uint64_t chip_hash, const CallableUploadPlacement &placement,
    const ChipCallable &image
) {
    auto &logger = HostLogger::get_instance();
    if (!logger.is_enabled(simpler::log::LogLevel::TIMING)) return;
    constexpr size_t header_bytes = offsetof(ChipCallable, storage_);
    const auto chip_dev = placement.chip_dev;
    logger.log(
        simpler::log::LogLevel::TIMING, __func__,
        "Callable image: device=%d runner=%p chip_hash=0x%lx chip_dev=0x%lx alloc_base=0x%lx "
        "alignment_shift=%lu block_align=%zu alloc_bytes=%zu upload_bytes=%zu "
        "header_bytes=%zu signature_bytes=%zu orchestration_bytes=%u children=%d",
        device_id, runner, chip_hash, chip_dev, placement.alloc_base, chip_dev - placement.alloc_base,
        placement.block_align, placement.alloc_bytes, placement.upload_bytes, header_bytes, image.signature_bytes(),
        image.binary_size(), image.child_count()
    );
    size_t previous_end = header_bytes + image.binary_end_in_storage();
    for (int32_t i = 0; i < image.child_count(); ++i) {
        const CoreCallable &child = image.child(i);
        const size_t child_offset = header_bytes + image.child_offset(i);
        const size_t text_offset = child_offset + CoreCallable::binary_data_offset();
        const uint64_t code_hash = simpler::common::utils::fnv1a_64(child.binary_data(), child.binary_size());
        logger.log(
            simpler::log::LogLevel::TIMING, __func__,
            "Callable code: device=%d runner=%p chip_hash=0x%lx chip_dev=0x%lx func_id=%d "
            "child_offset=%zu child_padding=%zu text_offset=%zu text_align=%u "
            "code_begin=0x%lx code_end_exclusive=0x%lx code_bytes=%u code_fnv1a64=0x%lx",
            device_id, runner, chip_hash, chip_dev, image.child_func_id(i), child_offset, child_offset - previous_end,
            text_offset, child.binary_align(), child.resolved_addr(), child.resolved_addr() + child.binary_size(),
            child.binary_size(), code_hash
        );
        previous_end = text_offset + child.binary_size();
    }
}
