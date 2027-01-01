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

namespace wse {
class GroupRun;
class SramStorage;

// One progress thread per Device. Each grouped run binds its own transport and request state.
class UrmaEngine {
public:
    using DmaEngines = std::vector<std::unique_ptr<DmaEngine>>;
    UrmaEngine();
    ~UrmaEngine();
    UrmaEngine(const UrmaEngine &) = delete;
    UrmaEngine &operator=(const UrmaEngine &) = delete;
    void bind(GroupRun &group, uint32_t device, MemoryWindow registration, SramStorage &storage, const DmaEngines &dma);
    void unbind() noexcept;
    UrmaPort port();
    // Called once the Group has admitted all ranks.
    void start(std::function<void()> cancel_run);
    void cancel() noexcept;
    bool finish() noexcept;

private:
    struct State;
    std::unique_ptr<State> state_;
    std::mutex mutex_;
    std::condition_variable changed_;
    bool active_ = false;
    bool stopping_ = false;
    std::thread thread_;
};
}  // namespace wse
