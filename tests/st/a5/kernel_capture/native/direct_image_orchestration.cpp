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

extern "C" void hbg_capture_orchestration(const ChipTaskArgs &args) {
    rt_set_outer_calendar_hash(0);
    const uint32_t shape[]{16}, index[]{0};
    TensorCreateInfo intermediate(shape, 1, DataType::INT32);
    CoreTaskArgs first;
    first.add_input(args.tensor(0).ref());
    first.add_output(intermediate);
    first.add_scalar(get_tensor_data<int32_t>(args.tensor(2).ref(), 1, index));
    auto values = rt_submit_aiv_task(0, first);

    // The table is the only path to the producer. Bind resolves the view's
    // byte address into the Host word before the driver uploads it.
    auto &word = *reinterpret_cast<uint64_t *>(args.scalar<uint64_t>(0));
    const auto view = values.get_ref(0).slice(0, 1, 16);
    const simpler::hbg::IndirectTensorInput inputs[]{{view, word}};
    CoreTaskArgs second;
    second.add_output(args.tensor(1).ref());
    second.add_scalar(args.scalar<uint64_t>(1));
    MixedKernels kernels;
    kernels.aiv0_kernel_id = 1;
    rt_submit_task(kernels, second, inputs, 1);

    auto costs = rt_calendar_cost_profile();
    costs.task_cycles = {100, 200};
    if (!rt_set_calendar_costs(costs)) rt_report_fatal(SIMPLER_ERROR_INVALID_ARGS, "Calendar rejected matching costs");
}
