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
using View = simpler::hbg::Tensor;

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 6}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    rt_wse_bind_sram(4);
    uint32_t full[]{32}, tile[]{16};
    const uint32_t cores[]{0, 36};
    WseCommTaskSpec spec;
    View values[2];
    for (uint32_t dst = 0; dst < 2; ++dst) {
        values[dst] = rt_wse_tensor(cores[dst], TensorCreateInfo(full, 1, DataType::FLOAT32), DepMode::DATA_DRIVEN);
        spec.output(values[dst]);
    }
    for (uint32_t src = 0; src < 2; ++src) {
        const auto block = spec.block(cores[src], 1);
        const uint32_t offset[]{src * 16};
        for (uint32_t dst = 0; dst < 2; ++dst)
            spec.copy(block, args.tensor(src).ref(), values[dst].view(tile, offset), dst);
    }
    rt_submit_wse_comm_task(spec);
    for (uint32_t dst = 0; dst < 2; ++dst) {
        CoreTaskArgs reader;
        reader.add_input(values[dst]);
        reader.add_output(args.tensor(2 + dst).ref());
        rt_submit_wse_comm_task(reader);
    }
}
