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

#include <stdint.h>

#include "platform_comm/comm_context.h"
#include "orchestration_api.h"

extern "C" {

__attribute__((visibility("default"))) OrchestrationConfig
sdma_deferred_completion_orchestration_config(const ChipTaskArgs &orch_args) {
    (void)orch_args;
    return OrchestrationConfig{.expected_arg_count = 9};
}

__attribute__((visibility("default"))) OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &orch_args) {
    return sdma_deferred_completion_orchestration_config(orch_args);
}

__attribute__((visibility("default"))) void sdma_deferred_completion_orchestration(const ChipTaskArgs &orch_args) {
    if (orch_args.tensor_count() != 3 || orch_args.scalar_count() != 6) {
        LOG_ERROR("sdma_deferred_completion_demo: expected 3 tensors and 6 scalars");
        return;
    }
    const simpler::tmr::Tensor &input = orch_args.tensor(0).ref();
    const simpler::tmr::Tensor &out = orch_args.tensor(1).ref();
    const simpler::tmr::Tensor &result = orch_args.tensor(2).ref();
    const uint64_t comm_ctx = orch_args.scalar<uint64_t>(0);
    const uint32_t elems = orch_args.scalar<uint32_t>(1);
    const uint32_t repeats = orch_args.scalar<uint32_t>(2);
    const uint32_t chunk = orch_args.scalar<uint32_t>(3);
    const uint32_t blocks = orch_args.scalar<uint32_t>(4);
    const uint32_t lanes = orch_args.scalar<uint32_t>(5);

    auto submit_transfer = [lanes, blocks](CoreTaskArgs &args) {
        if (lanes >= 2) {
            MixedKernels mix;
            mix.aiv0_kernel_id = 0;
            mix.aiv1_kernel_id = 0;
            return rt_submit_task(mix, args);
        }
        if (blocks > 1) {
            args.launch_spec.set_block_num(static_cast<int16_t>(blocks));
        }
        return rt_submit_aiv_task(0, args);
    };

    CoreTaskArgs producer;
    producer.add_input(input);
    producer.add_output(out);
    producer.add_scalar(comm_ctx);
    producer.add_scalar(elems);
    producer.add_scalar(repeats);
    producer.add_scalar(chunk);
    producer.add_scalar(0);
    producer.add_scalar(lanes);
    producer.add_scalar(blocks);
    submit_transfer(producer);

    CoreTaskArgs consumer;
    consumer.add_input(out);
    consumer.add_output(result);
    consumer.add_scalar(elems);
    rt_submit_aiv_task(1, consumer);
}

}  // extern "C"
