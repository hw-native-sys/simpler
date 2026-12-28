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

#include "wse/urma_types.h"
#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace wse {
// Only the service holds these mappings. Offsets are relative to home GM or the source Core's application SRAM.
using UrmaSourceMapper =
    std::function<std::shared_ptr<const std::byte>(uint32_t device, int32_t core, uint64_t offset, uint64_t bytes)>;

// One instance per participating Device and grouped invocation.
class UrmaEngine {
public:
    UrmaEngine(
        const std::string &path, const std::vector<int32_t> &devices, uint32_t device, uint32_t domain_width,
        const std::vector<SramAllocation> &allocations, const UrmaRegistration *windows, size_t count,
        UrmaSourceMapper map_source, MemoryWindow home_gm = {}
    );
    ~UrmaEngine();
    UrmaEngine(const UrmaEngine &) = delete;
    UrmaEngine &operator=(const UrmaEngine &) = delete;
    UrmaPort port();
    // The service stays parked until group admission succeeds and Notify words are initialized.
    void start(const std::function<void()> &await_group = {});
    void cancel() noexcept;
    bool finish() noexcept;

private:
    struct State;
    std::unique_ptr<State> state_;
};
}  // namespace wse
