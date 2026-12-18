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
#include "tensor.h"
#include "intrinsic.h"
#include "../../../../common/peer.h"

extern "C" void kernel_entry(int64_t *args) {
    const auto &table = *reinterpret_cast<const Tensor *>(args[0]);
    const auto *endpoints = reinterpret_cast<const peer::Endpoint *>(table.buffer.addr + table.start_offset);
    const unsigned device = args[2], sources = args[3], core = get_core_id(), pe = get_pe_id();
    for (unsigned source = 0; source < sources; ++source) {
        const auto &endpoint = endpoints[source];
        if (!endpoint.published || endpoint.device_id != device || endpoint.core_id != core) continue;
        auto publisher = peer::mixed_group(
            reinterpret_cast<uint8_t *>(endpoint.sram), endpoint.extent, source, sources, endpoints, device
        );
        publisher.publish_striped(publisher.local, endpoint.extent, pe);
    }
}
