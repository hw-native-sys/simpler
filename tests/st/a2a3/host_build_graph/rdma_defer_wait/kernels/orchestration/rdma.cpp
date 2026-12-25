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

extern "C" __attribute__((visibility("default"))) OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return OrchestrationConfig{.expected_arg_count = 8};
}

extern "C" __attribute__((visibility("default"))) void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const auto &fetched = args.tensor(3).ref();
    CoreTaskArgs transfer;
    transfer.launch_spec.set_may_defer(true);
    transfer.add_input(args.tensor(0).ref(), args.tensor(1).ref(), args.tensor(2).ref());
    transfer.add_output(fetched);
    transfer.add_scalar(args.scalar<uint64_t>(0), args.scalar<uint64_t>(1), args.scalar<uint64_t>(2));
    rt_submit_aiv_task(0, transfer);

    // The consumer must see the peer's GET data even when the AIV finished first.
    CoreTaskArgs consumer;
    consumer.add_input(fetched);
    consumer.add_output(args.tensor(4).ref());
    rt_submit_aiv_task(1, consumer);
}
