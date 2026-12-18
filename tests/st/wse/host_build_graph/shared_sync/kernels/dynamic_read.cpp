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
#include "common/peer.h"
#include "tensor.h"
#include <unistd.h>
namespace {
uint8_t *bytes(int64_t arg) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(arg);
    return reinterpret_cast<uint8_t *>(tensor.buffer.addr) + tensor.start_offset * get_element_size(tensor.dtype);
}
}  // namespace
extern "C" void kernel_entry(int64_t *args) {
    const auto *selector = reinterpret_cast<const uint32_t *>(bytes(args[1]));
    const auto choice = selector[0];
    if (args[11] & 2) {
        char token = 1;
        if (write(selector[1], &token, 1) != 1 || read(selector[2], &token, 1) != 1) __builtin_trap();
    }
    const auto rank = static_cast<unsigned>(args[12]), device = static_cast<unsigned>(args[14]);
    auto *output = bytes(args[2]);
    if (args[11] & 1) {
        const auto *regions = reinterpret_cast<const peer_regions::Region *>(bytes(args[0]));
        const peer_regions::Group group{nullptr, rank, 4, 8, device, regions, nullptr};
        peer::copy_bytes(output, reinterpret_cast<const uint8_t *>(group.segment_source(choice, 0, 64)), 64);
        peer::copy_bytes(output + 64, reinterpret_cast<const uint8_t *>(group.segment_source(choice, 192, 4)), 4);
    } else {
        const auto *endpoints = reinterpret_cast<const peer::Endpoint *>(bytes(args[0]));
        const auto size = static_cast<uint64_t>(args[13]);
        const auto group =
            peer::mixed_group(reinterpret_cast<uint8_t *>(endpoints[rank].sram), size, rank, 4, endpoints, device);
        peer::copy_bytes(
            output, reinterpret_cast<const uint8_t *>(group.peer_address(choice, endpoints[rank].sram, size)), size
        );
    }
}
