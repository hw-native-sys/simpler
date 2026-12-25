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

#include "arg_with_deps.h"      // NOLINT(build/include_subdir)
#include "orchestration_api.h"  // NOLINT(build/include_subdir)

#define FUNC_PRODUCER_AIC 0
#define FUNC_SYNC_CONSUMER_AIV 1
#define FUNC_PRODUCER_AIV 2

extern "C" {

__attribute__((visibility("default"))) OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &orch_args) {
    (void)orch_args;  // NOLINT(readability/casting)
    return OrchestrationConfig{
        .expected_arg_count = 3,
    };
}

static constexpr int32_t PRODUCER_BASE_CL = 8;
static constexpr int32_t MAX_PRODUCER_BLOCKS = 72;

static TaskId submit_producer(const simpler::tmr::Tensor &out, bool use_pending, int32_t producer_blocks) {
    CoreTaskArgs args;
    args.add_inout(out);
    args.add_scalar(PRODUCER_BASE_CL);
    args.launch_spec.set_block_num(static_cast<int16_t>(producer_blocks));
    args.set_allow_early_resolve(true);
    if (use_pending) return rt_submit_aiv_task(FUNC_PRODUCER_AIV, args).task_id();
    return rt_submit_aic_task(FUNC_PRODUCER_AIC, args).task_id();
}

static void
submit_consumer(const simpler::tmr::Tensor &out, TaskId producer, int32_t producer_blocks, int16_t consumer_blocks) {
    CoreTaskArgsWithDeps<1> args;
    args.add_inout(out);
    args.add_scalar(PRODUCER_BASE_CL);
    args.add_scalar(producer_blocks);
    args.launch_spec.set_block_num(consumer_blocks);
    args.launch_spec.set_require_sync_start(true);
    args.add_dep(producer);
    rt_submit_aiv_task(FUNC_SYNC_CONSUMER_AIV, args);
}

__attribute__((visibility("default"))) void aicpu_orchestration_entry(const ChipTaskArgs &orch_args) {
    const simpler::tmr::Tensor &output = orch_args.tensor(0).ref();
    const bool use_pending = orch_args.scalar(0) != 0;
    const int16_t consumer_blocks = orch_args.scalar<int16_t>(1);
    const int32_t aiv_count = static_cast<int32_t>(rt_available_aiv_count());
    const int32_t producer_blocks = use_pending ? aiv_count : 1;

    if (producer_blocks > MAX_PRODUCER_BLOCKS || consumer_blocks <= 0 || consumer_blocks > aiv_count ||
        consumer_blocks > PRODUCER_BASE_CL) {
        rt_report_fatal(
            SIMPLER_ERROR_INVALID_ARGS, "invalid local geometry: aivs=%d producers=%d consumer=%d", aiv_count,
            producer_blocks, consumer_blocks
        );
        return;
    }

    rt_scope_begin(ScopeMode::MANUAL);
    TaskId producer = submit_producer(output, use_pending, producer_blocks);
    submit_consumer(output, producer, producer_blocks, consumer_blocks);
    rt_scope_end();
}

}  // extern "C"
