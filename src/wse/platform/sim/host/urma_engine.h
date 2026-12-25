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

#include "dma_engine.h"
#include "wse/urma_types.h"
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

struct SchedulerGraphView;

namespace wse {
class GroupRun;
class SramStorage;
// Only ordinary local application SRAM and home GM are addressable here.
struct UrmaRegion {
    int32_t core;
    uint64_t logical_base, native_base, bytes;
    MemoryWindow graph_pool{};  // Native range excluded from URMA.
};

class UrmaService;

// One communication context per participating Device and grouped run.
// The Device owns the backing, mappings and service thread; the run owns
// all transport, allocation and request state until communication drains.
class UrmaEngine {
public:
    using DmaEngines = std::vector<std::unique_ptr<DmaEngine>>;
    UrmaEngine(
        UrmaService &service, GroupRun &group, uint32_t device, std::vector<UrmaRegion> local_regions,
        const SramStorage &storage, const DmaEngines &dma, const SchedulerGraphView *graph = nullptr
    );
    ~UrmaEngine();
    UrmaEngine(const UrmaEngine &) = delete;
    UrmaEngine &operator=(const UrmaEngine &) = delete;
    UrmaPort port();
    // Called once the Group has admitted all ranks.
    void start(std::function<void()> cancel_run);
    void cancel() noexcept;
    bool finish() noexcept;

private:
    friend class UrmaService;
    struct State;
    UrmaService &service_;
    std::unique_ptr<State> state_;
};

// One persistent progress thread per Device. The engine owns its state until wait returns.
class UrmaService {
public:
    UrmaService();
    ~UrmaService();

private:
    friend class UrmaEngine;
    void start(UrmaEngine::State &run);
    void wait(UrmaEngine::State &run) noexcept;
    std::mutex mutex_;
    std::condition_variable changed_;
    UrmaEngine::State *active_ = nullptr;
    bool stopping_ = false;
    std::thread thread_;
};
}  // namespace wse
