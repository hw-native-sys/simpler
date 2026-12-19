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
#include <thread>
#include <vector>

namespace wse {
enum class DmaPhase { Submit, Begin, Complete };
struct DmaTraceEntry {
    DmaPhase phase;
    uint32_t core, pe;
    int32_t src_core;
    uint32_t src_device;
    uint32_t dst_core, dst_device;
    DmaEvent event;
    DmaTransfer transfer;
    uint64_t src_offset, dst_offset, timestamp_ns;
};
// Observers handle their own capture failures and must not throw from either thread.
using DmaObserver = std::function<void(const DmaTraceEntry &)>;

class DmaEngine {
public:
    DmaEngine(uint32_t core, const std::vector<SramAllocation> &windows, MemoryWindow home_gm, uint32_t domain_width);
    ~DmaEngine();
    DmaPort port();
    void bind(DmaDescriptor *slots, DmaCompletionWord *words, MemoryWindow app_sync, DmaObserver observer = {});
    void unbind() noexcept;

private:
    MemoryWindow sram_window(uint32_t device, uint32_t core) const;
    DmaEvent push(uint32_t pe, const DmaPush &request, const DmaRoutes &routes);
    DmaEvent submit(uint32_t pe, const DmaTransfer &transfer);
    bool completed(DmaEvent event) const;
    void wait(DmaEvent event);
    void release(DmaEvent event);
    void run();
    DmaTraceEntry record(DmaPhase phase, uint32_t slot) const;
    const uint32_t core_;
    const std::vector<SramAllocation> windows_;
    const uint32_t cores_;
    const uint32_t domain_width_;
    const MemoryWindow home_gm_;
    std::mutex mutex_;
    std::condition_variable changed_;
    bool accepting_ = false, stopping_ = false;
    uint32_t pending_ = 0, next_slot_ = 0;
    uint64_t last_id_ = 0;
    DmaDescriptor *slots_ = nullptr;
    DmaCompletionWord *words_ = nullptr;
    MemoryWindow sync_{};
    DmaObserver observer_;
    std::thread worker_;
};
}  // namespace wse
