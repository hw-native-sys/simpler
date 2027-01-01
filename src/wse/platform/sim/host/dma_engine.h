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

#include "wse/dma_types.h"
#include "wse/urma_types.h"
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace wse {
class NotificationState;

inline bool fits_dma_rows(uint64_t size, uint64_t offset, uint64_t rows, uint64_t width, uint64_t stride) {
    return rows && width && offset < size && width <= size - offset &&
           (rows == 1 || stride <= (size - offset - width) / (rows - 1));
}

inline bool fits_dma_window(MemoryWindow window, uint64_t address, uint64_t rows, uint64_t width, uint64_t stride) {
    return window.base && address >= window.base &&
           fits_dma_rows(window.bytes, address - window.base, rows, width, stride);
}

enum class DmaPhase { Submit, Begin, Complete };
struct DmaTraceEntry {
    DmaPhase phase;
    uint32_t core, pe;
    int32_t src_core;
    uint32_t src_device;
    uint32_t dst_core, dst_device;
    DmaEvent event;
    DmaTransfer transfer;
    uint64_t src_offset, dst_offset, completion_address, timestamp_ns;
    uint64_t last_write_ns{};
    bool sa_notify{};
};
// Observers handle their own capture failures and must not throw from either thread.
using DmaObserver = std::function<void(const DmaTraceEntry &)>;

class DmaEngine {
public:
    DmaEngine(uint32_t core, const std::vector<SramAllocation> &windows, MemoryWindow home_gm, uint32_t device_id = 0);
    ~DmaEngine();
    DmaPort port();
    // URMA validates both windows and submits a transfer without a counter.
    // Wake runs under the DMA lock and only signals the issuer.
    static constexpr uint32_t RuntimeSlots = PE_PER_CORE * UrmaSlotsPerPe;
    DmaEvent submit_urma(uint32_t slot, const DmaTransfer &transfer, std::function<void()> wake = {});
    bool try_reap(DmaEvent event);
    void drain_runtime() noexcept;
    void bind(
        DmaDescriptor *slots, DmaCompletionWord *words, MemoryWindow app_sync, DmaObserver observer = {},
        NotificationState *sa = nullptr
    );
    void unbind() noexcept;

private:
    struct RuntimeSlot {
        DmaDescriptor descriptor{};
        DmaCompletionWord word{};
        std::function<void()> wake;
    };
    std::vector<RuntimeSlot> runtime_;
    DmaDescriptor &descriptor(uint32_t slot) {
        return slot < DmaSlotsPerCore ? slots_[slot] : runtime_[slot - DmaSlotsPerCore].descriptor;
    }
    DmaCompletionWord *word(uint32_t slot) {
        return slot < DmaSlotsPerCore ? words_ + slot : &runtime_[slot - DmaSlotsPerCore].word;
    }
    DmaEvent submit(uint32_t pe, const DmaTransfer &transfer);
    DmaEvent enqueue(uint32_t slot, const DmaTransfer &t, bool prefetch, int32_t dst_window, bool sa_notify);
    bool completed(DmaEvent event, bool runtime = false);
    bool is_sa_key(uint64_t address) const;
    void wait_source(DmaEvent event);
    void run();
    DmaTraceEntry record(DmaPhase phase, uint32_t slot) const;
    const uint32_t core_;
    const std::vector<SramAllocation> windows_;
    const uint32_t device_id_;
    const MemoryWindow home_gm_;
    std::mutex mutex_;
    std::condition_variable changed_;
    bool accepting_ = false, stopping_ = false;
    uint32_t pending_ = 0, next_slot_ = 0;
    uint64_t last_id_ = 0;
    DmaDescriptor *slots_ = nullptr;
    DmaCompletionWord *words_ = nullptr;
    DmaObserver observer_;
    MemoryWindow app_sync_{};
    NotificationState *sa_{};
    std::thread worker_;
};
}  // namespace wse
