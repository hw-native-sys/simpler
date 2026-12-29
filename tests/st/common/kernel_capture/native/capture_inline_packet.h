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

#include <cstring>
#include "common/launch_entry_args.h"
#include "common/kernel_args.h"
#include "platform/include/host/platform_compile_info.h"
#include "runtime.h"
#include "task_interface/task_args.h"
#include "runtime/rts/rts_kernel.h"

namespace simpler::capture_test {

// TMR also builds this observer. The HBG probe checks the wire size against its Tensor type.
inline constexpr size_t hbg_tensor_bytes = 2 * HBG_IMAGE_ALIGNMENT;

// Read the SDK's actual submitted extent before following either packet-relative section.
struct InlineCpuPacket {
    uint64_t workspace_address = 0;
    uint32_t graph_bytes = 0;
    HbgExecutionImage image{};
    const unsigned char *image_section = nullptr;
    bool valid = false;
};

template <typename Desc>
inline void observe_inline_payload(
    InlineCpuPacket &result, const unsigned char *packet, uint32_t bytes, const KernelArgs &header, const Desc &desc
) {
    const auto offset = runtime_launch_payload_offset(header.runtime_descriptor_bytes);
    if (offset > bytes) return;
    if constexpr (sizeof(Desc) != RUNTIME_LAUNCH_DESCRIPTOR_BYTES) {
        if (desc.entry_args_source_ != static_cast<uint32_t>(EntryArgsSource::RuntimeLaunch) ||
            desc.entry_tensor_count_ > CHIP_MAX_TENSOR_ARGS || desc.entry_scalar_count_ > CHIP_MAX_SCALAR_ARGS)
            return;
        result.valid = bytes - offset == size_t(desc.entry_tensor_count_) * sizeof(ChipTensor) +
                                             size_t(desc.entry_scalar_count_) * sizeof(uint64_t);
    } else {
        const auto section = desc.image_section;
        const uint64_t graph_end = uint64_t(offset) + desc.graph_section_bytes;
        if (graph_end > bytes || section.offset != hbg_execution_image_offset(graph_end) || section.offset > bytes ||
            section.bytes > bytes - section.offset || section.bytes < sizeof(HbgExecutionImage))
            return;
        result.graph_bytes = desc.graph_section_bytes;
        result.image_section = packet + section.offset;
        auto &image = result.image;
        std::memcpy(&image, result.image_section, sizeof(image));
        const uint64_t payload = section.bytes - sizeof(image);
        result.valid = image.working_address != 0 && image.bytes > 0 && image.bytes <= payload &&
                       image.mutable_prefix_bytes <= image.bytes &&
                       (payload - image.bytes) % sizeof(HbgImageReference) == 0 &&
                       image.reference_count == (payload - image.bytes) / sizeof(HbgImageReference);
    }
}

inline InlineCpuPacket observe_inline_cpu_packet(const rtCpuKernelArgs_t *args) {
    InlineCpuPacket result{};
    if (!args || args->baseArgs.isNoNeedH2DCopy || !args->baseArgs.args ||
        args->baseArgs.argsSize < sizeof(KernelArgs) ||
        (args->baseArgs.hostInputInfoNum == 0) != (args->baseArgs.hostInputInfoPtr == nullptr))
        return result;
    const auto *packet = static_cast<const unsigned char *>(args->baseArgs.args);
    KernelArgs header{};
    std::memcpy(&header, packet, sizeof(header));
    const auto bytes = args->baseArgs.argsSize;
    const auto descriptor = header.runtime_section;
    if (descriptor.packet_bytes != bytes || descriptor.descriptor_offset != LAUNCH_ENVELOPE_HEADER_BYTES ||
        descriptor.descriptor_offset > bytes || header.runtime_descriptor_bytes != RUNTIME_LAUNCH_DESCRIPTOR_BYTES ||
        header.runtime_descriptor_bytes > bytes - descriptor.descriptor_offset)
        return result;
    DeviceRuntimeLaunchDesc desc{};
    std::memcpy(&desc, packet + descriptor.descriptor_offset, header.runtime_descriptor_bytes);
    result.workspace_address = reinterpret_cast<uint64_t>(desc.gm_sm_ptr_);
    observe_inline_payload(result, packet, bytes, header, desc);
    if (args->baseArgs.hostInputInfoNum == 0) return result;
    // Only A5 HBG relocates Tensor pointers. Both the slot and the complete
    // descriptor must be inside the read-only part of the submitted image.
    if (!result.valid || !result.image_section || std::strcmp(get_platform(), "a5") != 0 ||
        result.image.reference_count != 1 || result.image.mutable_prefix_bytes != HBG_SNAPSHOT_HEADER_BYTES)
        return {};
    const size_t image = result.image_section - packet + sizeof(result.image);
    const size_t begin = image + result.image.mutable_prefix_bytes;
    const size_t end = image + result.image.bytes;
    for (size_t i = 0; i < args->baseArgs.hostInputInfoNum; ++i) {
        const auto &rel = args->baseArgs.hostInputInfoPtr[i];
        if (rel.addrOffset < begin || rel.addrOffset % alignof(uint64_t) || rel.addrOffset + sizeof(uint64_t) > end ||
            rel.dataOffset < begin || rel.dataOffset % HBG_IMAGE_ALIGNMENT || rel.dataOffset + hbg_tensor_bytes > end)
            return {};
    }
    return result;
}
}  // namespace simpler::capture_test
