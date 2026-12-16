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
#pragma once
#include "orchestration_api.h"

namespace domain_fence {
inline TaskId
submit(uint32_t child_id, const Tensor &control, unsigned word, uint64_t target, const TaskId &dependency) {
    CoreTaskArgs task;
    auto words = control;
    words.manual_dep = true;
    task.add_inout(words);
    task.add_scalar(word);
    task.add_scalar(target);
    task.set_dependencies(&dependency, 1);
    return rt_submit_wse_task(child_id, task, {.placement = {{0, {0}}}}).task_id();
}
}  // namespace domain_fence
