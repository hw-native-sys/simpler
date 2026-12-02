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

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "aicpu/platform_entry_args.h"
#include "common/kernel_args.h"
#include "common/launch_entry_args.h"
#include "runtime.h"
#include "task_interface/task_args.h"

// RTS argument storage guarantees no Runtime cache-line alignment. Each AICPU
// invocation keeps its descriptor view until its own device entry returns.
class RuntimeLaunchView {
public:
    RuntimeLaunchView() = default;
    RuntimeLaunchView(const RuntimeLaunchView &) = delete;
    RuntimeLaunchView &operator=(const RuntimeLaunchView &) = delete;
    Runtime *bind(const KernelArgs &args) {
        entry_args_ = {};
        rejection_control_ = nullptr;
        execution_image_ = nullptr;
        execution_image_bytes_ = 0;
        const auto section = args.runtime_section;
        if (args.runtime_descriptor_bytes != RUNTIME_LAUNCH_DESCRIPTOR_BYTES ||
            section.descriptor_offset != LAUNCH_ENVELOPE_HEADER_BYTES ||
            section.packet_bytes < runtime_launch_payload_offset(args.runtime_descriptor_bytes) ||
            reinterpret_cast<uintptr_t>(&args) > UINTPTR_MAX - section.packet_bytes)
            return nullptr;
        const auto *base = reinterpret_cast<const unsigned char *>(&args);
        Runtime *local = copy_descriptor(base + section.descriptor_offset, args.runtime_descriptor_bytes);
        entry_args_.args_base = &args;
        entry_args_.runtime_descriptor_offset = section.descriptor_offset;
        entry_args_.runtime_descriptor_bytes = args.runtime_descriptor_bytes;
        if (bind_payload(args, *local)) return local;
        // A properly framed control prefix can still accompany an invalid
        // argument tail. Only use such a prefix for the existing rejection
        // lifecycle, never for runtime work or image restoration. The RTS
        // entry has no independent allocation-length or pointer-ownership
        // proof; structurally invalid control must not authorize cleanup.
        if (args.run_result_epoch != 0 && args.regs != 0 && local->dev.shared_state_addr != 0 &&
            local->get_worker_count() >= 0 && local->get_worker_count() <= PLATFORM_MAX_CORES &&
            local->get_aicpu_launch_count() > 0 &&
            local->get_aicpu_launch_count() <= PLATFORM_MAX_AICPU_THREADS_JUST_FOR_LAUNCH &&
            local->get_aicpu_allowed_cpu_count() >= 0 &&
            static_cast<size_t>(local->get_aicpu_allowed_cpu_count()) <= local->aicpu_allowed_cpus_capacity()) {
            rejection_control_ = local;
        }
        entry_args_ = {};
        execution_image_ = nullptr;
        execution_image_bytes_ = 0;
        return nullptr;
    }

    // Non-null only for a payload rejection with a usable control prefix.
    Runtime *control_for_rejection() const { return rejection_control_; }

    const PlatformEntryArgs &entry_args() const { return entry_args_; }
    const void *execution_image() const { return execution_image_; }
    size_t execution_image_bytes() const { return execution_image_bytes_; }

private:
    template <typename RuntimeType>
    bool bind_payload(const KernelArgs &args, const RuntimeType &runtime) {
        const auto &desc = runtime.dev;
        const auto section = args.runtime_section;
        const size_t offset = runtime_launch_payload_offset(args.runtime_descriptor_bytes);
        if constexpr (sizeof(desc) == RUNTIME_LAUNCH_DESCRIPTOR_BYTES) {
            uint64_t graph_end = offset;
            if (desc.graph_section_source == static_cast<uint32_t>(GraphSectionSource::LaunchEnvelope)) {
                if (desc.graph_section_offset != offset || desc.graph_section_bytes == 0 ||
                    desc.graph_section_base != 0)
                    return false;
                graph_end += desc.graph_section_bytes;
            } else if (desc.graph_section_source != static_cast<uint32_t>(GraphSectionSource::None) ||
                       desc.graph_section_offset != 0 || desc.graph_section_bytes != 0 ||
                       desc.graph_section_base != 0) {
                return false;
            }
            if (graph_end > section.packet_bytes) return false;
            const auto image = desc.image_section;
            if (image.bytes == 0) {
                if (image.offset != 0 || graph_end != section.packet_bytes) return false;
            } else {
                if (image.offset != hbg_execution_image_offset(graph_end) || image.bytes < sizeof(HbgExecutionImage) ||
                    image.offset > section.packet_bytes || image.bytes > section.packet_bytes - image.offset ||
                    (uint64_t(image.offset) + image.bytes != section.packet_bytes &&
                     section.packet_bytes != HBG_DIRECT_IMAGE_MIN_PACKET_BYTES))
                    return false;
                execution_image_ = reinterpret_cast<const unsigned char *>(&args) + image.offset;
                execution_image_bytes_ = image.bytes;
            }
            entry_args_.graph_offset = desc.graph_section_offset;
            entry_args_.graph_bytes = desc.graph_section_bytes;
            entry_args_.graph_source = desc.graph_section_source;
        } else {
            if (desc.entry_args_source_ != static_cast<uint32_t>(EntryArgsSource::RuntimeLaunch) ||
                desc.entry_tensor_count_ > CHIP_MAX_TENSOR_ARGS || desc.entry_scalar_count_ > CHIP_MAX_SCALAR_ARGS ||
                args.run_result_epoch == 0)
                return false;
            const size_t bytes = size_t(desc.entry_tensor_count_) * sizeof(ChipTensor) +
                                 size_t(desc.entry_scalar_count_) * sizeof(uint64_t);
            if (section.packet_bytes - offset != bytes) return false;
            entry_args_.offset = static_cast<uint32_t>(offset);
            entry_args_.tensor_count = desc.entry_tensor_count_;
            entry_args_.scalar_count = desc.entry_scalar_count_;
            entry_args_.source = desc.entry_args_source_;
        }
        return true;
    }

    Runtime *copy_descriptor(const void *source, uint32_t bytes) {
        constexpr uintptr_t alignment = alignof(DeviceRuntimeLaunchDesc);
        const uintptr_t address = (reinterpret_cast<uintptr_t>(storage_) + alignment - 1) & ~(alignment - 1);
        void *aligned = reinterpret_cast<void *>(address);
        std::memcpy(aligned, source, bytes);
        return static_cast<Runtime *>(aligned);
    }

    PlatformEntryArgs entry_args_{};
    Runtime *rejection_control_{nullptr};
    const void *execution_image_{nullptr};
    size_t execution_image_bytes_{0};
    unsigned char storage_[RUNTIME_LAUNCH_DESCRIPTOR_BYTES + alignof(DeviceRuntimeLaunchDesc) - 1];
};
