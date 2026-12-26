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
#include "calendar_sync.h"
#include <stdexcept>
#include <vector>

namespace wse {
// This object lives only for Host preparation. Records are retained by the Host
// for DFX. Core executors receive fixed addresses and targets for completion words.
struct HostCalendarSyncLayout {
    SramRegion memory;
    std::vector<WseSyncWord> &words;

    WseCalendarBinding binding() {
        return {memory, this, [](void *opaque, uint32_t task, uint32_t block, uint32_t increments, WseSyncRole role) {
                    auto &layout = *static_cast<HostCalendarSyncLayout *>(opaque);
                    if (!increments || layout.words.size() >= layout.memory.reserve / sizeof(uint32_t))
                        throw std::runtime_error("WSE calendar sync SRAM capacity exhausted before launch");
                    const auto address = layout.memory.runtime_base + sizeof(uint32_t) * layout.words.size();
                    // The previous execution has drained. Bind relative to the value left
                    // by its writers, including a partially completed failed execution.
                    const auto initial = __atomic_load_n(reinterpret_cast<const uint32_t *>(address), __ATOMIC_RELAXED);
                    layout.words.push_back(
                        {address - layout.memory.base, task, block, initial, initial + increments, role}
                    );
                    return layout.words.back();
                }};
    }
};
}  // namespace wse
