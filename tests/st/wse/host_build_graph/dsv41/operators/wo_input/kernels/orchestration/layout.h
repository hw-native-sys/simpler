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
namespace layout {
constexpr unsigned HEADS = 0;
constexpr unsigned CODES = HEADS + 8192;
constexpr unsigned SCALES = CODES + 32768;
constexpr unsigned IO_BYTES = SCALES + 1024;

constexpr unsigned RANKS = 8;
constexpr unsigned PAYLOAD = 4096 + 128;
constexpr unsigned PACKET = 64;  // The first cache line holds the deployment marker.
constexpr unsigned ROTATION = PACKET + PAYLOAD;
constexpr unsigned GATHERED = ROTATION + 2048;
constexpr auto REQ = wse::uniform_requirements(RANKS, PAYLOAD, wse::allgather_requirements);
constexpr unsigned ALIGNMENT = 64;
constexpr unsigned TABLE = GATHERED + RANKS * PAYLOAD;
constexpr unsigned TABLE_BYTES = sizeof(wse::CollectiveGroup<RANKS>) + RANKS * sizeof(wse::CollectiveBuffer);
constexpr unsigned SCRATCH = TABLE + (TABLE_BYTES + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT;
constexpr unsigned SCRATCH_BYTES = (REQ.scratch_bytes + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT;
constexpr unsigned NOTIFY = SCRATCH + SCRATCH_BYTES;
constexpr unsigned COUNTERS = REQ.counter_count;
constexpr unsigned READY = 0;
constexpr unsigned END = NOTIFY + wse::collective_counter_bytes(COUNTERS);
constexpr unsigned REQUIRED = (END + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT;
static_assert(ALIGNMENT % REQ.alignment == 0);

constexpr wse::CollectiveBuffer buffer(uint32_t base) {
    return {base + PACKET, PAYLOAD,       base + GATHERED, RANKS * PAYLOAD, SCRATCH_BYTES ? base + SCRATCH : 0,
            SCRATCH_BYTES, base + NOTIFY, COUNTERS};
}
}  // namespace layout
