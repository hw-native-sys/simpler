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

#include <gtest/gtest.h>

#include <array>
#include <cstring>
#include <thread>

#include "host/sidecar_cpu_device.h"
#include "host/sidecar_host.h"

namespace {

using simpler::CpuSidecarDevice;
using simpler::CpuSidecarMemory;
using simpler::SidecarHost;
using simpler::SidecarRequest;
using R = SidecarResult;

constexpr uint32_t kCapacity = 265;
constexpr uint64_t kWait = 2'000'000'000;

class SidecarRingTest : public testing::Test {
protected:
    alignas(SIDECAR_SECTOR_BYTES) std::array<uint64_t, 512> storage_{};
    SidecarHost host_{storage_.data(), sizeof(storage_), kCapacity, kCapacity};
    CpuSidecarDevice device_{CpuSidecarMemory{storage_.data()}};

    void SetUp() override { ASSERT_EQ(device_.sidecar_open(), R::READY); }
};

std::string message(uint64_t sequence) {
    std::string bytes(kCapacity - (sequence % 137), '\0');
    for (size_t i = 0; i < bytes.size(); ++i)
        bytes[i] = static_cast<char>(sequence * 23 + i * 41 + (i >> 5));
    return bytes;
}

TEST_F(SidecarRingTest, LayoutUsesDistinctSectors) {
    SidecarLayout layout{};
    std::memcpy(&layout, storage_.data(), sizeof(layout));
    uint64_t previous = SIDECAR_CANCEL_WORD;
    for (const auto &slot : layout.slots) {
        for (const auto offset :
             {slot.request_sequence, slot.response_sequence, slot.consume_ack, slot.request, slot.response}) {
            EXPECT_EQ(offset % SIDECAR_SECTOR_WORDS, 0);
            EXPECT_GT(offset, previous);
            previous = offset;
        }
        EXPECT_GE((slot.response - slot.request) * sizeof(uint64_t), kCapacity + sizeof(uint64_t));
    }
    EXPECT_GE(
        SidecarHost::storage_bytes(kCapacity, kCapacity) - previous * sizeof(uint64_t), kCapacity + sizeof(uint64_t)
    );
}

TEST_F(SidecarRingTest, TenThousandRoundTripsAcrossThreads) {
    constexpr uint64_t kRounds = 10'000;
    std::thread service([&] {
        for (uint64_t sequence = 1; sequence <= kRounds; ++sequence) {
            SidecarRequest request;
            if (const auto result = host_.sidecar_take(request, kWait); result != R::READY) {
                EXPECT_EQ(result, R::READY);
                break;
            }
            EXPECT_EQ(request.ticket.epoch, host_.epoch());
            EXPECT_EQ(request.ticket.sequence, sequence);
            EXPECT_EQ(request.opcode, sequence + 5);
            EXPECT_EQ(request.payload, message(sequence));
            EXPECT_EQ(host_.sidecar_reply(request.ticket, 0, message(sequence + 1)), R::READY);
        }
    });

    uint64_t completed = 0;
    for (uint64_t sequence = 1; sequence <= kRounds; sequence += 2) {
        SidecarTicket tickets[SIDECAR_SLOT_COUNT]{};
        for (uint64_t slot = 0; slot < SIDECAR_SLOT_COUNT; ++slot) {
            const uint64_t seq = sequence + slot;
            const auto data = message(seq);
            EXPECT_EQ(
                device_.sidecar_submit(
                    seq + 5, reinterpret_cast<const uint8_t *>(data.data()), data.size(), tickets[slot]
                ),
                R::READY
            );
        }
        for (auto ticket : tickets) {
            std::array<uint8_t, kCapacity> response;
            uint32_t size{};
            int32_t status{};
            const auto result = device_.sidecar_wait(ticket, response.data(), response.size(), size, status, kWait);
            EXPECT_EQ(result, R::READY);
            if (result != R::READY) break;
            EXPECT_EQ(status, 0);
            EXPECT_EQ(std::string(reinterpret_cast<const char *>(response.data()), size), message(ticket.sequence + 1));
            EXPECT_EQ(device_.sidecar_consume(ticket), R::READY);
            EXPECT_TRUE(host_.sidecar_consumed(ticket));
            ++completed;
        }
        if (completed != sequence + 1) {
            host_.sidecar_cancel();
            break;
        }
    }
    service.join();
    EXPECT_EQ(completed, kRounds);
    host_.sidecar_close();
}

TEST_F(SidecarRingTest, FullSlotsTimeoutOutOfOrderResponseAndError) {
    SidecarTicket first{}, second{}, third{};
    SidecarRequest request;
    uint32_t size{};
    int32_t status{};
    uint8_t response[8]{};
    EXPECT_EQ(host_.sidecar_take(request), R::PENDING);
    EXPECT_EQ(host_.sidecar_take(request, 10'000), R::TIMEOUT);
    ASSERT_EQ(device_.sidecar_submit(1, nullptr, 0, first), R::READY);
    ASSERT_EQ(device_.sidecar_submit(2, nullptr, 0, second), R::READY);
    ASSERT_EQ(device_.sidecar_submit(3, nullptr, 0, third), R::BUSY);
    EXPECT_EQ(device_.sidecar_submit(3, nullptr, 0, third, 10'000), R::TIMEOUT);
    EXPECT_EQ(device_.sidecar_wait(first, response, sizeof(response), size, status), R::PENDING);
    EXPECT_EQ(device_.sidecar_wait(first, response, sizeof(response), size, status, 10'000), R::TIMEOUT);
    EXPECT_EQ(device_.sidecar_consume(first), R::INVALID);
    EXPECT_EQ(host_.sidecar_reply(first, 0, ""), R::INVALID);
    ASSERT_EQ(host_.sidecar_take(request), R::READY);
    EXPECT_EQ(request.ticket.sequence, first.sequence);
    ASSERT_EQ(host_.sidecar_take(request), R::READY);
    EXPECT_EQ(request.ticket.sequence, second.sequence);
    EXPECT_EQ(host_.sidecar_reply(second, 0, "second"), R::READY);
    EXPECT_EQ(device_.sidecar_wait(second, response, sizeof(response), size, status), R::READY);
    EXPECT_EQ(device_.sidecar_consume(second), R::READY);
    EXPECT_EQ(device_.sidecar_submit(3, nullptr, 0, third), R::BUSY);
    EXPECT_EQ(host_.sidecar_reply(first, -98, "first"), R::READY);
    EXPECT_EQ(host_.sidecar_reply(first, 0, ""), R::INVALID);
    EXPECT_EQ(device_.sidecar_wait(first, response, 1, size, status), R::INVALID);
    EXPECT_EQ(device_.sidecar_wait(first, response, sizeof(response), size, status), R::FAILED);
    EXPECT_EQ(status, -98);
    EXPECT_EQ(std::string(reinterpret_cast<const char *>(response), size), "first");
    EXPECT_EQ(device_.sidecar_consume(first), R::READY);
    EXPECT_EQ(device_.sidecar_consume(first), R::INVALID);
    EXPECT_EQ(device_.sidecar_submit(3, nullptr, 0, third), R::READY);
    EXPECT_EQ(third.sequence, 3);
}

TEST_F(SidecarRingTest, CancelAndReopenRejectsOldTickets) {
    SidecarTicket old{}, current{};
    SidecarRequest request;
    uint32_t size{};
    int32_t status{};
    ASSERT_EQ(device_.sidecar_submit(1, nullptr, 0, old), R::READY);
    ASSERT_EQ(host_.sidecar_take(request), R::READY);
    host_.sidecar_cancel();
    EXPECT_EQ(host_.sidecar_take(request), R::CANCELLED);
    EXPECT_EQ(host_.sidecar_reply(old, 0, ""), R::CANCELLED);
    EXPECT_EQ(device_.sidecar_wait(old, nullptr, 0, size, status, kWait), R::CANCELLED);
    EXPECT_FALSE(host_.sidecar_consumed(old));
    host_.sidecar_close();

    SidecarHost fresh(storage_.data(), sizeof(storage_), 0, 0);
    CpuSidecarDevice producer(CpuSidecarMemory{storage_.data()});
    ASSERT_EQ(producer.sidecar_open(), R::READY);
    ASSERT_EQ(producer.sidecar_submit(2, nullptr, 0, current), R::READY);
    EXPECT_NE(current.epoch, old.epoch);
    EXPECT_EQ(current.sequence, old.sequence);
    EXPECT_EQ(fresh.sidecar_take(request), R::READY);
    EXPECT_EQ(fresh.sidecar_reply(old, 0, ""), R::INVALID);
    EXPECT_FALSE(fresh.sidecar_consumed(old));
    EXPECT_EQ(producer.sidecar_wait(old, nullptr, 0, size, status), R::INVALID);
    EXPECT_EQ(fresh.sidecar_reply(current, 0, ""), R::READY);
    EXPECT_EQ(producer.sidecar_wait(current, nullptr, 0, size, status), R::READY);
    EXPECT_EQ(producer.sidecar_consume(current), R::READY);
}

}  // namespace
