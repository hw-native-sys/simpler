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

#include <stddef.h>

#include "sidecar_ring.h"

#if defined(__CCE_AICORE__)
#define SIDECAR_DEVICE_FN [aicore]
#else
#define SIDECAR_DEVICE_FN
#endif

namespace simpler {

// Memory supplies ordered publication/observation and the clock for one
// producer. Only the A5 implementation touches mapped Host DDR on AICore.
template <typename Memory>
class SidecarDevice {
public:
    SIDECAR_DEVICE_FN explicit SidecarDevice(Memory memory) :
        memory_(memory) {}

    SIDECAR_DEVICE_FN SidecarResult sidecar_open() {
        if (layout_.epoch != 0) return SidecarResult::INVALID;
        layout_.epoch = memory_.read(offsetof(SidecarLayout, epoch) / sizeof(uint64_t));
        if (layout_.epoch == 0) return SidecarResult::INVALID;
        layout_.request_capacity = memory_.read(offsetof(SidecarLayout, request_capacity) / sizeof(uint64_t));
        layout_.response_capacity = memory_.read(offsetof(SidecarLayout, response_capacity) / sizeof(uint64_t));
        for (uint64_t i = 0; i < SIDECAR_SLOT_COUNT; ++i) {
            const uint64_t base = (offsetof(SidecarLayout, slots) + i * sizeof(SidecarSlotLayout)) / sizeof(uint64_t);
            auto &slot = layout_.slots[i];
            slot.request_sequence =
                memory_.read(base + offsetof(SidecarSlotLayout, request_sequence) / sizeof(uint64_t));
            slot.response_sequence =
                memory_.read(base + offsetof(SidecarSlotLayout, response_sequence) / sizeof(uint64_t));
            slot.consume_ack = memory_.read(base + offsetof(SidecarSlotLayout, consume_ack) / sizeof(uint64_t));
            slot.request = memory_.read(base + offsetof(SidecarSlotLayout, request) / sizeof(uint64_t));
            slot.response = memory_.read(base + offsetof(SidecarSlotLayout, response) / sizeof(uint64_t));
        }
        return cancelled() ? SidecarResult::CANCELLED : SidecarResult::READY;
    }

    SIDECAR_DEVICE_FN SidecarResult sidecar_submit(
        uint32_t opcode, const uint8_t *data, uint32_t size, SidecarTicket &ticket, uint64_t timeout_ticks = 0
    ) {
        if (!layout_.epoch || !next_ || size > layout_.request_capacity || (size && !data))
            return SidecarResult::INVALID;
        const auto index = next_ & 1;
        const auto &slot = layout_.slots[index];
        const auto start = memory_.now();
        while (true) {
            if (cancelled()) return SidecarResult::CANCELLED;
            if (!in_flight_[index]) break;
            if (!timeout_ticks) return SidecarResult::BUSY;
            if (memory_.now() - start >= timeout_ticks) return SidecarResult::TIMEOUT;
        }
        memory_.write(slot.request, (uint64_t{opcode} << 32) | size);
        for (uint64_t offset = 0; offset < size; offset += sizeof(uint64_t)) {
            uint64_t word = 0;
            for (uint64_t byte = 0; byte < sizeof(uint64_t) && offset + byte < size; ++byte) {
                word |= uint64_t{data[offset + byte]} << (8 * byte);
            }
            memory_.write(slot.request + 1 + offset / sizeof(uint64_t), word);
        }
        memory_.flush_request(slot.request, sizeof(uint64_t) + uint64_t{size});
        memory_.publish(slot.request_sequence, next_);
        ticket = {layout_.epoch, next_};
        in_flight_[index] = next_++;
        return SidecarResult::READY;
    }

    SIDECAR_DEVICE_FN SidecarResult sidecar_wait(
        SidecarTicket ticket, uint8_t *data, uint32_t capacity, uint32_t &size, int32_t &status,
        uint64_t timeout_ticks = 0
    ) {
        if (!valid(ticket)) return SidecarResult::INVALID;
        const auto index = ticket.sequence & 1;
        const auto &slot = layout_.slots[index];
        const auto start = memory_.now();
        while (true) {
            if (cancelled()) return SidecarResult::CANCELLED;
            if (memory_.observe(slot.response_sequence) == ticket.sequence) break;
            if (!timeout_ticks) return SidecarResult::PENDING;
            if (memory_.now() - start >= timeout_ticks) return SidecarResult::TIMEOUT;
        }
        const auto meta = memory_.read(slot.response);
        size = static_cast<uint32_t>(meta);
        if (size > capacity || size > layout_.response_capacity || (size && !data)) return SidecarResult::INVALID;
        status = static_cast<int32_t>(meta >> 32);
        for (uint64_t offset = 0; offset < size; offset += sizeof(uint64_t)) {
            const auto word = memory_.read(slot.response + 1 + offset / sizeof(uint64_t));
            for (uint64_t byte = 0; byte < sizeof(uint64_t) && offset + byte < size; ++byte) {
                data[offset + byte] = static_cast<uint8_t>(word >> (8 * byte));
            }
        }
        read_[index] = true;
        return status == 0 ? SidecarResult::READY : SidecarResult::FAILED;
    }

    SIDECAR_DEVICE_FN SidecarResult sidecar_consume(SidecarTicket ticket) {
        const auto index = ticket.sequence & 1;
        if (!valid(ticket) || !read_[index]) return SidecarResult::INVALID;
        if (cancelled()) return SidecarResult::CANCELLED;
        memory_.publish(layout_.slots[index].consume_ack, ticket.sequence);
        read_[index] = false;
        in_flight_[index] = 0;
        return SidecarResult::READY;
    }

private:
    SIDECAR_DEVICE_FN bool valid(SidecarTicket ticket) const {
        return ticket.epoch == layout_.epoch && ticket.sequence != 0 &&
               in_flight_[ticket.sequence & 1] == ticket.sequence;
    }
    SIDECAR_DEVICE_FN bool cancelled() const { return memory_.observe(SIDECAR_CANCEL_WORD) == layout_.epoch; }

    Memory memory_;
    SidecarLayout layout_{};
    uint64_t next_{1};
    uint64_t in_flight_[SIDECAR_SLOT_COUNT]{};
    bool read_[SIDECAR_SLOT_COUNT]{};
};

}  // namespace simpler

#undef SIDECAR_DEVICE_FN
