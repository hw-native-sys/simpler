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
#include <stdexcept>

namespace wse {
// This handle borrows the Device port for the current kernel invocation.
class SaHandle {
public:
    // The receiving Core owns this key across Tasks in one Device Run.
    void init(uintptr_t counter_addr, uint32_t initial_bytes = 0) const {
        check_sram_reads();
        port_.init(port_.context, core_, counter_addr, initial_bytes);
    }

    // Any sender can publish valid payload bytes after a synchronous store completes.
    void publish(uintptr_t counter_addr, uint32_t bytes) const {
        check_sram_reads();
        port_.publish(port_.context, counter_addr, bytes);
    }

    // Only the receiving Core can subscribe. The target is an absolute byte count.
    void subscribe(uintptr_t counter_addr, uint32_t expected, uint32_t event_id) const {
        port_.subscribe(port_.context, task_, core_, counter_addr, expected, event_id);
    }

    // Acquire the published stores and consume only this Core's event.
    void wait(uint32_t event_id) const { port_.wait(port_.context, task_, core_, event_id); }

private:
    friend SaHandle bind_sa(const int64_t *);
    SaHandle(const SaPort &port, const LocalContext &local) :
        port_(port),
        task_(local.task_ref),
        core_(local.core_id) {}
    const SaPort &port_;
    uint64_t task_;
    uint32_t core_;
};

inline SaHandle bind_sa(const int64_t *args) {
    const auto *local = args ? reinterpret_cast<const LocalContext *>(args[SPMD_LOCAL_CONTEXT_INDEX]) : nullptr;
    const auto *global = args ? reinterpret_cast<const GlobalContext *>(args[SPMD_GLOBAL_CONTEXT_INDEX]) : nullptr;
    if (!local || local->core_id < 0 || !global || !global->sa.context)
        throw std::logic_error("WSE SA requires a bound kernel context");
    return SaHandle(global->sa, *local);
}
}  // namespace wse
