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
#include "wse/counter_types.h"
#include <stdexcept>
namespace wse {
class Counter {
public:
    uint64_t arrive() const { return port_.arrive(port_.context, ref_, endpoint_); }
    uint64_t wait_until(uint64_t threshold) const {
        return port_.wait_until(port_.context, ref_, threshold, endpoint_);
    }

private:
    friend Counter init_counter(const int64_t *, uint32_t);
    Counter(CounterPort port, CounterRef ref, CounterEndpoint endpoint) :
        port_(port),
        ref_(ref),
        endpoint_(endpoint) {}
    CounterPort port_;
    CounterRef ref_;
    CounterEndpoint endpoint_;
};
inline Counter init_counter(const int64_t *args, uint32_t slot) {
    if (!args || get_core_id() < 0) throw std::invalid_argument("WSE counter requires an executing PE");
    const auto *local = reinterpret_cast<const LocalContext *>(args[SPMD_LOCAL_CONTEXT_INDEX]);
    const auto *global = reinterpret_cast<const GlobalContext *>(args[SPMD_GLOBAL_CONTEXT_INDEX]);
    if (!local || slot >= local->counter_count || !global || !global->counters.context)
        throw std::invalid_argument("WSE counter is not bound to this kernel invocation");
    return Counter(
        global->counters, global->counters.bind(global->counters.context, local->counter_indices[slot]),
        {local->task_ref, uint32_t(local->block_idx), uint32_t(get_core_id()), uint32_t(get_pe_id())}
    );
}
inline uint64_t arrive(const Counter &counter) { return counter.arrive(); }
inline uint64_t wait_until(const Counter &counter, uint64_t threshold) { return counter.wait_until(threshold); }
}  // namespace wse
