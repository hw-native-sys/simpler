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
#include <array>
#include <optional>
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
    void bind(DmaDescriptor *slots, DmaCompletionWord *words, MemoryWindow app_sync, DmaObserver observer = {});
    void unbind() noexcept;

private:
    DmaEvent submit(uint32_t pe, const DmaTransfer &transfer);
    bool completed(DmaEvent event) const;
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
// Runtime-internal receive DMA. It uses a separate worker and bounded tickets
// from the kernel-facing per-PE DMA engine, so progress cannot require a PE's
// DMA slots or a free PE. The source is this Device's private Batcher GM.
class BatcherDmaEngine {
public:
    BatcherDmaEngine(MemoryWindow batcher, std::vector<MemoryWindow> destinations);
    ~BatcherDmaEngine();
    void bind(std::function<void()> completion);
    void clear_observer() noexcept;
    std::optional<DmaEvent> submit(const DmaTransfer &transfer);
    bool test(DmaEvent event);
    void release(DmaEvent event);
    void drain() noexcept;
    void unbind() noexcept;

private:
    static constexpr uint32_t slots = 8;
    struct Request {
        DmaTransfer transfer{};
        uint64_t id{};
        bool complete{};
    };
    Request &request(DmaEvent event);
    void run();
    const MemoryWindow batcher_;
    const std::vector<MemoryWindow> destinations_;
    std::array<Request, slots> requests_{};
    std::mutex mutex_;
    std::condition_variable changed_;
    std::function<void()> completion_;
    bool accepting_ = false, stopping_ = false;
    uint32_t pending_ = 0, next_ = 0;
    uint64_t last_id_ = 0;
    std::thread worker_;
};
}  // namespace wse
