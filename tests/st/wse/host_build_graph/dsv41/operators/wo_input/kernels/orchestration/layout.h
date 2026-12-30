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
constexpr unsigned EXCHANGE = (END + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT;
constexpr unsigned ROT_HOP_NOTIFY = 0;
constexpr unsigned ROT_BCAST_NOTIFY = 8;
constexpr unsigned ATTN_HOP_NOTIFY = 16;
constexpr unsigned ATTN_DIST_NOTIFY = 24;
constexpr unsigned ROT_META = 32;
constexpr unsigned ROT_STAGE = 96;
constexpr unsigned ROT_TABLE = ROT_STAGE + 2048;
constexpr unsigned ROT_TABLE_BYTES =
    ((sizeof(wse::CollectiveGroup<64>) + 64 * sizeof(wse::CollectiveBuffer)) + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT;
constexpr unsigned ROT_SENDS = ROT_TABLE + ROT_TABLE_BYTES;
constexpr unsigned ROT_SENDS_BYTES = ((64 * sizeof(wse::AllToAllVSend)) + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT;
constexpr unsigned ATTN_GROUP = ROT_SENDS + ROT_SENDS_BYTES;
constexpr unsigned ATTN_GROUP_BYTES = (sizeof(wse::CollectiveGroup<64>) + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT;
constexpr unsigned ATTN_SENDS = ATTN_GROUP + ATTN_GROUP_BYTES;
constexpr unsigned ATTN_SENDS_BYTES = 512 * sizeof(wse::AllToAllVSend);
constexpr unsigned EXCHANGE_BYTES = ATTN_SENDS + ATTN_SENDS_BYTES;
constexpr unsigned REQUIRED = EXCHANGE + EXCHANGE_BYTES;
static_assert(REQUIRED <= 65536);
static_assert(ALIGNMENT % REQ.alignment == 0);

struct ExchangeHeader {
    uint32_t rot_hop_src_core;
    uint32_t rot_mode;  // 0=none, 1=broadcast<64>, 2=alltoallv<64>
    uint32_t rot_send_count;
    uint32_t attn_hop_bytes;
    uint32_t attn_hop_src_core;
    uint32_t attn_dist_bytes;
    uint32_t attn_send_count;
    uint32_t flags;  // bit 0: has_rot_hop, bit 1: has_attn_hop, bit 2: has_attn_dist
    uint32_t device;
    uint32_t local_core;
    uint32_t ex_off;
    uint32_t reserved;
};
static_assert(sizeof(ExchangeHeader) <= 64);

constexpr wse::CollectiveBuffer buffer(uint32_t base) {
    return {base + PACKET, PAYLOAD,       base + GATHERED, RANKS * PAYLOAD, SCRATCH_BYTES ? base + SCRATCH : 0,
            SCRATCH_BYTES, base + NOTIFY, COUNTERS};
}
static_assert(CODES == 8192 && SCALES == 40960 && IO_BYTES == 41984);
}  // namespace layout
