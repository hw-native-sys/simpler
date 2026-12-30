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
#include "inbox.h"

extern "C" void kernel_entry(int64_t *args) {
    const auto operation = static_cast<Operation>(args[0]);
    const unsigned rank = get_block_idx(args);
    if (operation == Operation::TwoProducers && rank != 2) return;
    if (operation == Operation::ReduceSum && rank != 0) return;

    const auto sa = wse::bind_sa(args);
    const unsigned rounds = operation == Operation::AllGather ? GatherRounds : 1;
    for (unsigned round = 0; round < rounds; ++round)
        sa.init(inbox_key(args, rank, round));
}
