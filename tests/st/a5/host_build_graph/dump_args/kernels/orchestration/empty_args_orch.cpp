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

#include "orchestration_api.h"  // NOLINT(build/include_subdir)

extern "C" __attribute__((visibility("default"))) OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return OrchestrationConfig{.expected_arg_count = 2};
}

extern "C" __attribute__((visibility("default"))) void aicpu_orchestration_entry(const ChipTaskArgs &orch_args) {
    rt_set_outer_calendar_hash(0);
    (void)orch_args;
    const uint32_t shape[] = {0};
    simpler::hbg::Tensor output;
    simpler::hbg::Tensor inout;
    output.init_external(nullptr, 0, shape, 1, DataType::FLOAT32, 0);
    inout.init_external(nullptr, 0, shape, 1, DataType::FLOAT32, 0);
    CoreTaskArgs args;
    args.add_output(output);
    args.add_inout(inout);
    args.dump(output, inout);
    rt_submit_aiv_task(0, args);
}
