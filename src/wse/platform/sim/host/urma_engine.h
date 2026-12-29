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
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace wse {
// Only ordinary local application SRAM and home GM are addressable here.
struct UrmaRegion {
    int32_t core;
    uint64_t logical_base, native_base, bytes;
};
using UrmaBatcherMapper = std::function<MemoryWindow(uint32_t peer_device)>;
using UrmaAccessCheck = std::function<void(
    uint64_t native_addr, uint64_t rows, uint64_t row_bytes, uint64_t stride, bool write, bool notify, bool local_source
)>;
struct UrmaDmaPort {
    std::function<std::optional<DmaEvent>(const DmaTransfer &)> submit;
    std::function<bool(DmaEvent)> test;
    std::function<void(DmaEvent)> release;
    std::function<void()> drain{};
};

// One Device service thread, blocked when no run owns its progress loop.
class UrmaService {
public:
    UrmaService();
    ~UrmaService();
    UrmaService(const UrmaService &) = delete;
    UrmaService &operator=(const UrmaService &) = delete;

private:
    friend class UrmaEngine;
    void start(void *context, void (*progress)(void *) noexcept);
    void wait(void *context) noexcept;
    struct State;
    std::unique_ptr<State> state_;
};

// One communication context per participating Device and grouped run.
// The Device owns the backing, mappings and service thread; the run owns
// all transport, allocation and request state until communication drains.
class UrmaEngine {
public:
    UrmaEngine(
        UrmaService &service, const std::string &path, const std::vector<int32_t> &devices, uint32_t device,
        uint32_t cores, const std::vector<UrmaRegion> &local_regions, MemoryWindow local_batcher,
        UrmaBatcherMapper map_batcher, UrmaDmaPort dma, UrmaAccessCheck check_access
    );
    ~UrmaEngine();
    UrmaEngine(const UrmaEngine &) = delete;
    UrmaEngine &operator=(const UrmaEngine &) = delete;
    UrmaPort port();
    void set_participants(const std::vector<int32_t> &ids);
    void start(const std::function<void()> &await_group = {});
    void cancel() noexcept;
    bool finish() noexcept;
    void wake() noexcept;

private:
    struct State;
    UrmaService &service_;
    std::unique_ptr<State> state_;
};
}  // namespace wse
