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
#include <cstdint>
#include <type_traits>

namespace wse {
// The Device lends one port to the executor for the lifetime of a Run.
struct SaPort {
    void *context{};
    void (*init)(void *, uint32_t core, uintptr_t address, uint32_t initial){};
    void (*publish)(void *, uintptr_t address, uint32_t count){};
    void (*subscribe)(void *, uint64_t task, uint32_t core, uintptr_t address, uint32_t expected, uint32_t event){};
    void (*wait)(void *, uint64_t task, uint32_t core, uint32_t event){};
    // Only the executor reports departures and cancellation.
    void (*depart)(void *, uint64_t task, uint32_t core){};
    void (*abort)(void *){};
};
static_assert(std::is_trivially_copyable_v<SaPort> && std::is_standard_layout_v<SaPort>);
}  // namespace wse
