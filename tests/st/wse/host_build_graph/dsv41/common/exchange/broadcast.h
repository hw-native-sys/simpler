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
#include <pto/pto-inst.hpp>

#include "../peer.h"

namespace exchange {
// A publication dependency makes the single source ready on every device.
// Stream directly into shared panels so receivers need no extra SRAM copy.
template <class T, unsigned Rows, unsigned Width, unsigned Panel>
class BroadcastFlatViews {
    static_assert(Width % Panel == 0);
    T *source;

public:
    BroadcastFlatViews(const peer::Group &group, T *local) {
        if (group.size() != 1) __builtin_trap();
        source =
            reinterpret_cast<T *>(group.peer_address(0, reinterpret_cast<uint64_t>(local), Rows * Width * sizeof(T)));
    }

    template <class Shared>
    __attribute__((always_inline)) inline void load(Shared &tile, unsigned col) const {
        if (col > Width - Panel || col % Panel) __builtin_trap();
        pto::global_tensor<T, pto::RowMajor<Rows, Width>> panel(source + col);
        pto::TLOAD<8>(tile, panel);  // PE0 supplies all four consumers.
    }
};
}  // namespace exchange
