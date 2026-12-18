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
#include <type_traits>

namespace sdma_cmo {
inline constexpr uint32_t kMagic = 0x434d4f35U;
inline constexpr uint16_t kVersion = 2;
inline constexpr uint32_t kPayloadDepth = 64;
inline constexpr uint64_t kUnrecorded = ~uint64_t{0};
inline constexpr uint64_t kChunkBytes = 64ULL * 1024 * 1024;

// STARS owns the first eight bytes and the channel array starting at byte 64.
struct Header {
    uint32_t flag;
    uint32_t total_queue_num;
    uint32_t magic;
    uint16_t version;
    uint16_t reserved;
    uint32_t channel_count;
    uint32_t state_offset;
    uint32_t state_stride;
    uint32_t payload_offset;
    uint32_t payload_stride;
    uint32_t padding[7];
};

struct Channel {
    uint32_t sq_head;
    uint32_t sq_tail;
    uint64_t sq_base;
    uint64_t sq_reg_base;
    uint32_t sq_depth;
    uint32_t sq_id;
    uint32_t cq_id;
    uint32_t logic_cq_id;
    uint64_t cqe_addr;
    uint32_t report_cqe_num;
    uint32_t stream_id;
    uint32_t dev_id;
    uint32_t reserved;
};

// Each physical AIV is the sole producer. SDMA writes only the completion word.
struct Cursor {
    uint64_t post_id;
    uint64_t tail_used;  // high 32 bits: next SQ slot, low 32 bits: SQEs since last drain
};
struct alignas(128) State {
    uint64_t done;
    uint8_t reserved[56];  // SDMA completion and AIV cursors occupy separate 64-byte regions.
    Cursor producer;
};
static_assert(sizeof(Header) == 64 && offsetof(Header, magic) == 8);
static_assert(sizeof(Channel) == 64 && offsetof(Channel, stream_id) == 52);
static_assert(sizeof(State) == 128 && offsetof(State, producer) == 64 && sizeof(Cursor) == 16);
static_assert(std::is_trivially_copyable_v<Header> && std::is_standard_layout_v<Header>);
static_assert(std::is_trivially_copyable_v<Channel> && std::is_standard_layout_v<Channel>);
static_assert(std::is_trivially_copyable_v<Cursor> && std::is_standard_layout_v<Cursor>);
static_assert(std::is_trivially_copyable_v<State> && std::is_standard_layout_v<State>);

constexpr uint32_t state_offset(uint32_t n) { return (sizeof(Header) + sizeof(Channel) * n + 127U) & ~127U; }
constexpr uint32_t payload_offset(uint32_t n) { return state_offset(n) + sizeof(State) * n; }
constexpr uint32_t workspace_bytes(uint32_t n) { return payload_offset(n) + n * kPayloadDepth * sizeof(uint64_t); }

template <class Words>
#if defined(__CCE_AICORE__)
__aicore__
#endif
    inline void write_sqe(
        Words words, uint32_t stream, uint32_t task, uint32_t opcode, uint64_t src, uint64_t dst, uint32_t bytes
    ) {
    // The AIV observes the in-order flag write. Neither SQE has a host CQ
    // consumer, so leave wrCqe clear to avoid backpressure on the report queue.
    // Write all 64 bytes even on reused SQ slots.
    words[0] = 11ULL | (uint64_t(stream & 0xffffU) << 32) | (uint64_t(task) << 48);
    words[1] = 254ULL << 48;
    words[2] = opcode | 0xf00U;
    words[3] = 0;
    words[4] = src;
    words[5] = dst;
    words[6] = bytes;
    words[7] = 0;
}
}  // namespace sdma_cmo
