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
#include "intrinsic.h"
#include "../orchestration/history_layout.h"
#include <wse/collective.h>
#include <wse/group.h>

extern "C" void kernel_entry(int64_t *args) {
    if (get_pe_id(args) == 0) {
        const auto &t = *reinterpret_cast<const Tensor *>(args[2]);
        const auto &scratch =
            *reinterpret_cast<const dsv41::mla_prolog::HistoryScratch *>(t.buffer.addr + t.start_offset);
        wse::alltoallv(args, scratch.group, &scratch.send, scratch.group.rank() < 80 ? 1u : 0u, scratch.receive);
    }
    wse::init_block_group(args).sync();
}
