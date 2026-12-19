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
#include "layout.h"

extern "C" void kernel_entry(int64_t *args) {
    using namespace pto;
    const auto group = wse::init_group(args, 0);
    const auto rank = group.rank();
    const auto &tensor = *reinterpret_cast<const Tensor *>(args[0]);
    const auto base =
        group.address(reinterpret_cast<uint8_t *>(tensor.buffer.addr) + tensor.start_offset + layout::Source[rank]);
    for (unsigned wave = 0; wave < layout::Waves; ++wave) {
        DmaLayout blocks(group.size());
        for (unsigned i = layout::First[rank]; i < layout::First[rank + 1]; ++i) {
            const auto &part = layout::Parts[i];
            if (part.wave == wave) blocks[part.destination] = {part.source_offset, part.displacement, part.bytes};
        }
        dma_collective_async(
            base, blocks, DmaCollective::AllToAllV, group, {DmaAccess::Write}, DmaTrafficClass::Deterministic,
            layout::Tag
        );
        group.sync();
    }
}
