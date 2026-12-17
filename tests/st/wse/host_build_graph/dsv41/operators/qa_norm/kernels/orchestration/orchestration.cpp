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
#include "submit.h"

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &args) {
    return {.expected_arg_count = 2 * args.scalar<unsigned>(2) + 3 + dsv41::CoreListWords};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    qa_norm::submit(
        args, 0, args.scalar<int64_t>(0), args.scalar<unsigned>(2), args.scalar<unsigned>(1) != 0,
        dsv41::CoreList(args, 3)
    );
}
