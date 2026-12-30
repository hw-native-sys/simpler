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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 1}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    CoreTaskArgs setup, sender, receiver;
    setup.add_inout(args.tensor(0).ref());
    setup.add_scalar(0);
    const auto ready = rt_submit_wse_task(0, setup, {.placement = {{6}}}).task_id();
    sender.add_inout(args.tensor(0).ref());
    sender.add_scalar(1);
    sender.set_dependencies(&ready, 1);
    const auto sent = rt_submit_wse_task(0, sender, {.placement = {{2}}}).task_id();
    receiver.add_inout(args.tensor(0).ref());
    receiver.add_scalar(2);
    receiver.set_dependencies(&sent, 1);
    rt_submit_wse_task(0, receiver, {.placement = {{6}}});
}
