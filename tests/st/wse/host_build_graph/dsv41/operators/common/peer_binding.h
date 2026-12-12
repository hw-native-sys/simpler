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
#include <cstdint>

namespace peer {
// The transport is a byte Tensor; native slicing checks the resulting bounds.
template <class Tensor>
inline auto publication_slot(const Tensor &transport, unsigned rank, uint64_t slot_bytes) {
    return transport.slice(0, uint64_t(rank) * slot_bytes, (uint64_t(rank) + 1) * slot_bytes);
}
}  // namespace peer
