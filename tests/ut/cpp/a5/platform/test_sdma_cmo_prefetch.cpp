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

#include <cstring>
#include <gtest/gtest.h>
#include "comm/sdma_cmo_workspace_types.h"
// Only the wire structs are needed. The device session types require CCE intrinsics.
#define PTO_COMM_ASYNC_ASYNC_TYPES_HPP
#include <pto/comm/async/sdma/sdma_types.hpp>
#undef PTO_COMM_ASYNC_ASYNC_TYPES_HPP

// Model a single queue with a delayed SDMA flag. Keep the real device control
// flow, replacing only the CCE memory, topology and cache intrinsics.
namespace {
enum class cache_line_t { SINGLE_CACHE_LINE };
enum class dcci_dst_t { CACHELINE_OUT };
constexpr int DSB_DDR = 0;
bool needs_acquire = false;
void dsb(int) { needs_acquire = false; }
void dcci(void *, cache_line_t, dcci_dst_t) { EXPECT_FALSE(needs_acquire); }
int get_block_idx() { return 0; }
int get_subblockdim() { return 1; }
int get_subblockid() { return 0; }
template <typename T>
void __builtin_cce_st_dev(T value, T *address, int) {
    EXPECT_FALSE(needs_acquire);
    *address = value;
}
const uint64_t *completion = nullptr;
uint64_t polls = 0;
uint64_t __builtin_cce_ld_dev(const uint64_t *address, int) {
    if (address == completion) {
        if (++polls <= 10000000) return 0;
        needs_acquire = true;
    }
    return *address;
}
}  // namespace

#define __CCE_AICORE__ 1
#define __DAV_VEC__ 1
#define __aicore__
#include "comm/sdma_cmo_prefetch.h"
#undef __aicore__
#undef __DAV_VEC__
#undef __CCE_AICORE__

namespace {
using namespace sdma_cmo;

struct Workspace {
    Header header{};
    Channel channel{};
    State state{};
    uint64_t payload[kPayloadDepth]{};

    Workspace() {
        header.magic = kMagic;
        header.version = kVersion;
        header.channel_count = 1;
        header.state_offset = state_offset(1);
        header.payload_offset = payload_offset(1);
    }
};
static_assert(offsetof(Workspace, state) == state_offset(1));
static_assert(offsetof(Workspace, payload) == payload_offset(1));

TEST(SdmaCmo, SplitTransferWrapsOddQueueAndRejectsAnOversizedBatchAtomically) {
    // This fixture records SQEs without dereferencing the synthetic GM source.
    Workspace ws;
    auto *base = reinterpret_cast<uint8_t *>(&ws);
    uint64_t queue[9][8]{};
    uint32_t doorbell = 7;
    ws.channel.sq_depth = 9;
    ws.channel.sq_base = reinterpret_cast<uint64_t>(queue);
    ws.channel.sq_reg_base = reinterpret_cast<uint64_t>(&doorbell);
    ws.state.producer.tail_used = uint64_t{7} << 32;
    auto *src = reinterpret_cast<const void *>(0x10000000ULL);
    EXPECT_EQ(a5_sdma_cmo_prefetch_submit(base, src, kChunkBytes + 1, true), 1U);
    EXPECT_EQ(doorbell, 1U);
    EXPECT_EQ(queue[7][6], kChunkBytes);
    EXPECT_EQ(queue[8][6], 1U);
    EXPECT_EQ(queue[8][4], queue[7][4] + kChunkBytes);
    EXPECT_EQ(queue[0][6], sizeof(uint64_t));
    const auto cursor = ws.state.producer;
    uint64_t snapshot[9][8];
    std::memcpy(snapshot, queue, sizeof(queue));
    EXPECT_EQ(a5_sdma_cmo_prefetch_submit(base, src, 2 * kChunkBytes + 1, true), 0U);
    EXPECT_EQ(ws.state.producer.tail_used, cursor.tail_used);
    EXPECT_EQ(ws.state.producer.post_id, cursor.post_id);
    EXPECT_EQ(doorbell, 1U);
    EXPECT_EQ(std::memcmp(snapshot, queue, sizeof(queue)), 0);
    EXPECT_EQ(a5_sdma_cmo_prefetch_submit(base, src, kChunkBytes, true), 2U);
    EXPECT_EQ(queue[1][6], kChunkBytes);
    EXPECT_EQ(doorbell, 3U);
}

TEST(SdmaCmo, RejectsMismatchedCursorLayoutBeforeReadingQueueState) {
    Workspace ws;
    uint64_t queue[8][8]{};
    uint32_t doorbell = 0;
    ws.channel.sq_base = reinterpret_cast<uint64_t>(queue);
    ws.channel.sq_reg_base = reinterpret_cast<uint64_t>(&doorbell);
    ws.channel.sq_depth = 8;
    auto *base = reinterpret_cast<uint8_t *>(&ws);
    uint8_t src = 0;
    ASSERT_EQ(a5_sdma_cmo_prefetch_submit(base, &src, sizeof(src), true), 1U);
    ws.state.done = 1;
    ASSERT_TRUE(a5_sdma_cmo_prefetch_wait(base, 1));
    ws.header.version = 1;
    EXPECT_EQ(a5_sdma_cmo_prefetch_submit(base, &src, sizeof(src), true), 0U);
    EXPECT_FALSE(a5_sdma_cmo_prefetch_wait(base, 1));
    EXPECT_EQ(doorbell, 2U);
}

TEST(SdmaCmo, WaitAndReuseRequireObservedCompletion) {
    Workspace ws;
    uint64_t queue[8][8]{};
    uint32_t doorbell = 0;
    ws.channel.sq_base = reinterpret_cast<uint64_t>(queue);
    ws.channel.sq_reg_base = reinterpret_cast<uint64_t>(&doorbell);
    ws.channel.sq_depth = 8;
    auto *base = reinterpret_cast<uint8_t *>(&ws);
    ws.state.done = 1;
    ws.state.producer.post_id = 1;
    completion = &ws.state.done;
    polls = 0;
    EXPECT_FALSE(a5_sdma_cmo_prefetch_wait(base, kUnrecorded));
    EXPECT_FALSE(a5_sdma_cmo_prefetch_wait(base, 2));
    EXPECT_EQ(polls, 0U);
    EXPECT_TRUE(a5_sdma_cmo_prefetch_wait(base, 1));
    EXPECT_FALSE(needs_acquire);
    EXPECT_EQ(polls, 10000001U);

    // Four data SQEs and the automatic marker fill the first batch.
    ws.state.producer.post_id = 0;
    uint8_t source[64]{};
    for (int i = 0; i < 4; ++i)
        EXPECT_EQ(a5_sdma_cmo_prefetch_submit(base, source, sizeof(source)), kUnrecorded);
    EXPECT_EQ(doorbell, 5U);
    polls = 0;
    EXPECT_EQ(a5_sdma_cmo_prefetch_submit(base, source, sizeof(source)), kUnrecorded);
    EXPECT_EQ(polls, 10000001U);
    EXPECT_EQ(doorbell, 6U);

    // An explicit marker reuses payload slot 1 and wraps the SQ.
    ws.state.producer.post_id = kPayloadDepth;
    polls = 0;
    EXPECT_EQ(a5_sdma_cmo_prefetch_submit(base, source, sizeof(source), true), kPayloadDepth + 1U);
    EXPECT_EQ(polls, 10000001U);
    EXPECT_EQ(doorbell, 0U);
    EXPECT_EQ(ws.payload[1], kPayloadDepth + 1U);
    completion = nullptr;
}

TEST(SdmaCmo, DynamicLayout) {
    EXPECT_EQ(workspace_bytes(64), 45184U);
    EXPECT_EQ(workspace_bytes(72), 50816U);
    for (auto count : {48U, 63U, 64U, 72U, 128U}) {
        EXPECT_GE(state_offset(count), sizeof(Header) + sizeof(Channel) * count);
        EXPECT_EQ(state_offset(count) % 128, 0U);
        EXPECT_EQ(payload_offset(count), state_offset(count) + sizeof(State) * count);
        EXPECT_EQ(workspace_bytes(count), payload_offset(count) + 512U * count);
    }
}

TEST(SdmaCmo, MatchesStarsQueueLayoutInPtoIsa) {
    using Flag = pto::comm::sdma::BatchWriteFlagInfo;
    using Queue = pto::comm::sdma::BatchWriteChannelInfo;
    EXPECT_EQ(sizeof(Header), sizeof(Flag));
    EXPECT_EQ(offsetof(Header, flag), offsetof(Flag, flag));
    EXPECT_EQ(offsetof(Header, total_queue_num), offsetof(Flag, totalQueueNum));
    EXPECT_EQ(offsetof(Header, magic), offsetof(Flag, reserved));
    EXPECT_EQ(sizeof(Channel), sizeof(Queue));
    EXPECT_EQ(offsetof(Channel, sq_head), offsetof(Queue, sq_head));
    EXPECT_EQ(offsetof(Channel, sq_tail), offsetof(Queue, sq_tail));
    EXPECT_EQ(offsetof(Channel, sq_base), offsetof(Queue, sq_base));
    EXPECT_EQ(offsetof(Channel, sq_reg_base), offsetof(Queue, sq_reg_base));
    EXPECT_EQ(offsetof(Channel, sq_depth), offsetof(Queue, sq_depth));
    EXPECT_EQ(offsetof(Channel, sq_id), offsetof(Queue, sq_id));
    EXPECT_EQ(offsetof(Channel, stream_id), offsetof(Queue, stream_id));
}

TEST(SdmaCmo, MatchesA5HardwareFieldsOnReusedSlot) {
    for (uint32_t op : {6U, 0U}) {
        const uint64_t src = 0x123456789abcULL;
        const uint64_t dst = op == 6 ? 0 : 0x4321fedcba98ULL;
        const uint32_t length = op == 6 ? 64U * 1024 * 1024 : 8U;
        pto::comm::sdma::BatchWriteItem item{};
        item.type = 11;
        item.wrCqe = 0;  // Completion is a GM flag. The Worker consumes no CQEs.
        item.rtStreamId = 0xabcd;
        item.taskId = 0x7654;
        item.kernelCredit = 254;
        item.opcode = op;
        item.sssv = item.dssv = item.sns = item.dns = 1;
        item.srcAddrLow = static_cast<uint32_t>(src);
        item.srcAddrHigh = src >> 32;
        item.dstAddrLow = static_cast<uint32_t>(dst);
        item.dstAddrHigh = dst >> 32;
        item.lengthMove = length;
        uint64_t words[8];
        static_assert(sizeof(words) == sizeof(item));
        std::memset(words, 0xff, sizeof(words));
        write_sqe(words, 0xabcd, 0x7654, op, src, dst, length);
        EXPECT_EQ(std::memcmp(words, &item, sizeof(words)), 0);
    }
}
}  // namespace
