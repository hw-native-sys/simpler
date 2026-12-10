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
#include "common.h"
extern "C" void kernel_entry(int64_t *args) {
    auto *arena = wo_projection::pointer<uint8_t>(args[0]);
    [[maybe_unused]] auto *gm = wo_projection::pointer<uint8_t>(args[1]);
    const unsigned rank = args[2], pe = get_pe_id();
    auto *partial = reinterpret_cast<float *>(arena + wo_projection::Partial);
    wo_projection::project_wo_b(
        reinterpret_cast<wo_projection::F8 *>(arena + wo_projection::Q),
        reinterpret_cast<wo_projection::E8 *>(arena + wo_projection::S),
        reinterpret_cast<wo_projection::F8 *>(arena + wo_projection::Wb),
        reinterpret_cast<wo_projection::E8 *>(arena + wo_projection::Sb), partial, rank, pe
    );
    wo_projection::publish_wo_partial(
        partial, reinterpret_cast<float *>(gm + wo_projection::PublishedPartial), rank, pe
    );
}
