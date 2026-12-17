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

#include "intrinsic.h"
#include "wse/dma_types.h"
#include <stdexcept>

namespace wse {
inline const DmaPort &dma_port(const int64_t *args) {
    const auto *global = reinterpret_cast<const GlobalContext *>(args[SPMD_GLOBAL_CONTEXT_INDEX]);
    if (!global || !global->dma.engine || get_core_id() < 0) throw std::logic_error("WSE DMA requires an active PE");
    return global->dma;
}

inline DmaEvent dma_submit(const int64_t *args, const DmaTransfer &transfer) {
    const auto &port = dma_port(args);
    return port.submit(port.engine, get_pe_id(), transfer);
}

inline bool dma_test(const int64_t *args, DmaEvent event) {
    const auto &port = dma_port(args);
    return port.test(port.engine, event);
}

inline void dma_wait(const int64_t *args, DmaEvent event) {
    const auto &port = dma_port(args);
    port.wait(port.engine, event);
}

// Release only after the last user of this event has observed completion.
inline void dma_release(const int64_t *args, DmaEvent event) {
    const auto &port = dma_port(args);
    port.release(port.engine, event);
}
}  // namespace wse
