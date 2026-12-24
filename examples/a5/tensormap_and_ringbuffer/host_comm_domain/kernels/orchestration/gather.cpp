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

#include "orchestration_api.h"

namespace {

template <typename Spec>
auto enable_deferred_completion(Spec &spec, int) -> decltype(spec.set_may_defer(true)) {
    spec.set_may_defer(true);
}

// TMR supplies completion slots without a launch declaration.
template <typename Spec>
void enable_deferred_completion(Spec &, long) {}

}  // namespace

extern "C" {
__attribute__((visibility("default"))) OrchestrationConfig host_comm_domain_config(const ChipTaskArgs &args) {
    (void)args;
    return OrchestrationConfig{.expected_arg_count = 5};
}

__attribute__((visibility("default"))) OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &args) {
    return host_comm_domain_config(args);
}

__attribute__((visibility("default"))) void host_comm_domain(const ChipTaskArgs &args) {
    CoreTaskArgs gather;
    gather.add_input(args.tensor(0).ref());
    gather.add_output(args.tensor(1).ref());
    gather.add_scalar(args.scalar<uint64_t>(0));
    const auto blocks = args.scalar<int32_t>(1);
    rt_set_outer_calendar_hash(blocks);
    gather.launch_spec.set_block_num(static_cast<int16_t>(blocks));
    gather.launch_spec.set_require_sync_start(blocks > 1);
    enable_deferred_completion(gather.launch_spec, 0);
    rt_submit_aiv_task(0, gather);

    CoreTaskArgs consume;
    consume.add_input(args.tensor(1).ref());
    consume.add_output(args.tensor(2).ref());
    rt_submit_aiv_task(1, consume);
}
}
