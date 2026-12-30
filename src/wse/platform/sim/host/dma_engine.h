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
#include <condition_variable>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

namespace wse {
// Row geometry and the range have already been checked against their windows.
bool overlaps_dma_rows(uint64_t base, uint64_t rows, uint64_t width, uint64_t stride, MemoryWindow range);
template <class Transfer>
inline bool overlaps_dma_notify(const Transfer &t) {
    return overlaps_dma_rows(t.dst, t.rows, t.row_bytes, t.dst_stride_bytes, {t.notify_address, sizeof(uint32_t)});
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
};
// Observers handle their own capture failures and must not throw from either thread.
using DmaObserver = std::function<void(const DmaTraceEntry &)>;

class DmaEngine {
public:
    DmaEngine(uint32_t core, const std::vector<SramAllocation> &windows, MemoryWindow home_gm, uint32_t domain_width);
    ~DmaEngine();
    DmaPort port();
    // A null PE selects a runtime slot and requires a live Batcher grant.
    // Wake runs under the DMA lock and only signals the issuer.
    static constexpr uint32_t RuntimeSlots = 8;
    std::optional<DmaEvent> submit(
        std::optional<uint32_t> pe, const DmaTransfer &transfer, MemoryWindow batcher = {},
        std::function<void()> wake = {}
    );
    bool try_reap(DmaEvent event);
    void drain_runtime() noexcept;
    void bind(DmaDescriptor *slots, DmaCompletionWord *words, MemoryWindow app_sync, DmaObserver observer = {});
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
    bool completed(DmaEvent event, bool runtime = false);
    void wait_source(DmaEvent event);
    void run();
    DmaTraceEntry record(DmaPhase phase, uint32_t slot) const;
    const uint32_t core_;
    const std::vector<SramAllocation> windows_;
    const uint32_t cores_, domain_width_;
    const MemoryWindow home_gm_;
    std::mutex mutex_;
    std::condition_variable changed_;
    bool accepting_ = false, stopping_ = false;
    uint32_t pending_ = 0, next_slot_ = 0;
    uint64_t last_id_ = 0;
    DmaDescriptor *slots_ = nullptr;
    DmaCompletionWord *words_ = nullptr;
    DmaObserver observer_;
    std::thread worker_;
};
}  // namespace wse
