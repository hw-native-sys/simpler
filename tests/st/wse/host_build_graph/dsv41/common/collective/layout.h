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
#include <wse/collective.h>

namespace layout {
enum Transfer : uint32_t { Attention = 110, Rotation = 114, KInput = 115, KCache = 116, KProducer = 117 };
struct Part {
    unsigned wave, destination, source_offset, displacement, bytes;
};
// Produced at specialization time from validated local byte spans. No absolute pointers.
#include "route.inc"
}  // namespace layout

namespace pto {
constexpr CollectiveApi<layout::Tags, layout::Capacities> dma_collective_async{};
}
