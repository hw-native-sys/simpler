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

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    if (args.tensor(0).ref().is_device_memory()) {
        CoreTaskArgs add;
        add.add_input(args.tensor(CHIP_MAX_TENSOR_ARGS).ref());
        add.add_input(args.tensor(args.tensor_count() - 2).ref());
        add.add_output(args.tensor(args.tensor_count() - 1).ref());
        rt_submit_wse_task(0, add, {.placement = {{3}}});
        return;
    }
    const uint32_t index[] = {0};
    uint32_t checksum = 0;
    for (int32_t i = 0; i < args.tensor_count() - 1; ++i) {
        checksum += (i + 1) * get_tensor_data<uint32_t>(args.tensor(i).ref(), 1, index);
    }
    for (int32_t i = 0; i < args.scalar_count(); ++i)
        checksum += (i + 1) * args.scalar<uint32_t>(i);
    set_tensor_data(args.tensor(args.tensor_count() - 1).ref(), 1, index, checksum);
}
