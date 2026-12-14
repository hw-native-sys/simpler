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

#include "host/sidecar_host.h"

#include <atomic>
#include <chrono>
#include <cstring>
#include <new>
#include <stdexcept>

#include "common/memory_barrier.h"

namespace simpler {
namespace {

constexpr uint64_t payload_words(uint32_t capacity) {
    const auto bytes = uint64_t{capacity} + sizeof(uint64_t);
    return ((bytes + SIDECAR_SECTOR_BYTES - 1) / SIDECAR_SECTOR_BYTES) * SIDECAR_SECTOR_WORDS;
}

uint64_t new_epoch() {
    static std::atomic<uint64_t> next{1};
    auto epoch = next.load(std::memory_order_relaxed);
    do {
        if (epoch == UINT64_MAX) throw std::overflow_error("Sidecar epochs exhausted");
    } while (!next.compare_exchange_weak(epoch, epoch + 1, std::memory_order_relaxed));
    return epoch;
}

SidecarLayout make_layout(uint32_t request_capacity, uint32_t response_capacity) {
    SidecarLayout layout{new_epoch(), request_capacity, response_capacity, {}};
    uint64_t offset = 2 * SIDECAR_SECTOR_WORDS;
    for (auto &slot : layout.slots) {
        slot.request_sequence = offset;
        slot.response_sequence = offset + SIDECAR_SECTOR_WORDS;
        slot.consume_ack = offset + 2 * SIDECAR_SECTOR_WORDS;
        slot.request = offset + 3 * SIDECAR_SECTOR_WORDS;
        slot.response = slot.request + payload_words(request_capacity);
        offset = slot.response + payload_words(response_capacity);
    }
    return layout;
}

uint64_t observe(const uint64_t &word) {
    const auto value = __atomic_load_n(&word, __ATOMIC_ACQUIRE);
    rmb();
    return value;
}

void publish(uint64_t &word, uint64_t value) {
    wmb();
    __atomic_store_n(&word, value, __ATOMIC_RELEASE);
    wmb();
}

}  // namespace

size_t SidecarHost::storage_bytes(uint32_t request_capacity, uint32_t response_capacity) {
    return sizeof(uint64_t) * (2 * SIDECAR_SECTOR_WORDS +
                               SIDECAR_SLOT_COUNT * (3 * SIDECAR_SECTOR_WORDS + payload_words(request_capacity) +
                                                     payload_words(response_capacity)));
}

SidecarHost::SidecarHost(void *storage, size_t bytes, uint32_t request_capacity, uint32_t response_capacity) :
    words_(static_cast<uint64_t *>(storage)),
    layout_(make_layout(request_capacity, response_capacity)) {
    const auto required = storage_bytes(request_capacity, response_capacity);
    if (!storage || reinterpret_cast<uintptr_t>(storage) % SIDECAR_SECTOR_BYTES || bytes < required)
        throw std::invalid_argument("Sidecar requires sufficient sector-aligned storage");
    for (size_t i = 0; i < required / sizeof(uint64_t); ++i)
        new (words_ + i) uint64_t{0};
    std::memcpy(words_, &layout_, sizeof(layout_));
    wmb();
}

SidecarResult SidecarHost::sidecar_take(SidecarRequest &request, uint64_t timeout_ns) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    while (true) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (cancelled_) return SidecarResult::CANCELLED;
            if (!next_) return SidecarResult::INVALID;
            const auto index = next_ & 1;
            const auto &slot = layout_.slots[index];
            if (observe(words_[slot.request_sequence]) == next_) {
                const auto meta = words_[slot.request];
                const auto size = static_cast<uint32_t>(meta);
                if (size > layout_.request_capacity) return SidecarResult::INVALID;
                request.payload.assign(reinterpret_cast<const char *>(words_ + slot.request + 1), size);
                request.ticket = {layout_.epoch, next_};
                request.opcode = static_cast<uint32_t>(meta >> 32);
                taken_[index] = next_++;
                return SidecarResult::READY;
            }
        }
        if (!timeout_ns) return SidecarResult::PENDING;
        const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        if (static_cast<uint64_t>(elapsed) >= timeout_ns) return SidecarResult::TIMEOUT;
    }
}

SidecarResult SidecarHost::sidecar_reply(SidecarTicket ticket, int32_t status, std::string_view payload) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (ticket.epoch != layout_.epoch || !ticket.sequence || payload.size() > layout_.response_capacity)
        return SidecarResult::INVALID;
    if (cancelled_) return SidecarResult::CANCELLED;
    const auto index = ticket.sequence & 1;
    if (taken_[index] != ticket.sequence) return SidecarResult::INVALID;
    const auto &slot = layout_.slots[index];
    words_[slot.response] = (uint64_t{static_cast<uint32_t>(status)} << 32) | payload.size();
    if (!payload.empty()) std::memcpy(words_ + slot.response + 1, payload.data(), payload.size());
    publish(words_[slot.response_sequence], ticket.sequence);
    taken_[index] = 0;
    return SidecarResult::READY;
}

bool SidecarHost::sidecar_consumed(SidecarTicket ticket) {
    std::lock_guard<std::mutex> lock(mutex_);
    return words_ && ticket.epoch == layout_.epoch && ticket.sequence &&
           observe(words_[layout_.slots[ticket.sequence & 1].consume_ack]) >= ticket.sequence;
}

void SidecarHost::sidecar_cancel() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (cancelled_) return;
    publish(words_[SIDECAR_CANCEL_WORD], layout_.epoch);
    cancelled_ = true;
}

void SidecarHost::sidecar_close() {
    std::lock_guard<std::mutex> lock(mutex_);
    cancelled_ = true;
    words_ = nullptr;
}

}  // namespace simpler
