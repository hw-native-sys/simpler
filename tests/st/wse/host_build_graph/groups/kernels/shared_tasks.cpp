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
#include "tensor.h"
#include "wse/group.h"
#include "wse/pipe_sync.h"
extern "C" void kernel_entry(int64_t *args) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(args[0]);
    auto *output = reinterpret_cast<uint32_t *>(tensor.buffer.addr) + tensor.start_offset;
    const auto stage = unsigned(args[1]), count = unsigned(args[2]);
    for (unsigned id = 0; id < count; ++id) {
        auto group = wse::init_group(args, id);
        const auto rank = group.rank();
        auto *data = output + stage * 512 + id * 64;
        const auto endpoint = group.member(rank);
        data[32 + rank * 4] = endpoint.device_id;
        data[33 + rank * 4] = endpoint.core_id;
        data[34 + rank * 4] = endpoint.pe_id;
        data[35 + rank * 4] = group.size();
        for (unsigned round = 1; round <= 3; ++round) {
            data[rank] = 1000 * id + 100 * stage + 10 * round + rank;
            pipe_sync();
            group.sync();
            uint32_t sum = 0;
            for (unsigned source = 0; source < group.size(); ++source)
                sum += data[source];
            data[8 + (round - 1) * 4 + rank] = sum;
            pipe_sync();
            group.sync();
        }
    }
}
