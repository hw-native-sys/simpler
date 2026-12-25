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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 6}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    rt_wse_bind_sram(3);
    const uint32_t shape[]{32};
    auto value = rt_wse_tensor(0, TensorCreateInfo(shape, 1, DataType::FLOAT32));
    WseCommTaskSpec producer;
    producer.copy(producer.block(36), args.tensor(0).ref(), value, producer.arrival(value));
    const auto sent = rt_submit_wse_comm_task(producer);
    if (rt_is_fatal()) return;

    WseCommTaskSpec forward;
    const auto local = forward.arrival(value);
    const auto remote = forward.arrival(args.tensor(1).ref());
    const bool peer_first = args.scalar<unsigned>(0);
    for (unsigned i = 0; i < 2; ++i) {
        if (i == unsigned(peer_first)) {
            forward.copy(forward.block(0), value, value, local);
        } else {
            const auto sender = forward.block(0, 1);
            forward.copy(sender, value, args.tensor(1).ref(), remote);
        }
    }
    // An explicit reference and the inferred wait must collapse into one.
    forward.blocks[peer_first].arrivals.push_back(sent.arrived(0));
    rt_submit_wse_comm_task(forward);
    CoreTaskArgs reader;
    reader.add_input(value);
    reader.add_output(args.tensor(2).ref());
    rt_submit_wse_comm_task(reader);
}
