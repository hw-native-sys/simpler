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
#include <mutex>
#include <string>
#include <string_view>

#include "common/sidecar_ring.h"

namespace simpler {

struct SidecarRequest {
    SidecarTicket ticket{};
    uint32_t opcode{};
    std::string payload;
};

class SidecarHost {
public:
    static size_t storage_bytes(uint32_t request_capacity, uint32_t response_capacity);

    // The caller owns the sector-aligned storage and any device registration.
    // Open initializes a fresh epoch before exposing the mapping to a producer.
    SidecarHost(void *storage, size_t bytes, uint32_t request_capacity, uint32_t response_capacity);

    uint64_t epoch() const { return layout_.epoch; }
    SidecarResult sidecar_take(SidecarRequest &request, uint64_t timeout_ns = 0);
    SidecarResult sidecar_reply(SidecarTicket ticket, int32_t status, std::string_view payload);
    bool sidecar_consumed(SidecarTicket ticket);
    void sidecar_cancel();

    // The owner must prove device retirement and join its service before close.
    // No platform mapping operation is performed by this borrowed host view.
    void sidecar_close();

private:
    uint64_t *words_;
    const SidecarLayout layout_;
    std::mutex mutex_;
    uint64_t next_{1};
    uint64_t taken_[SIDECAR_SLOT_COUNT]{};
    bool cancelled_{false};
};

}  // namespace simpler
