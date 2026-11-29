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
#include <pto/cpu/trace.hpp>
#include "wse_tile_probe.h"

// The pinned CPU instruction dispatcher creates a typed PtoInstrTraceScope
// immediately around each implementation, after resolving its wait arguments.
namespace pto::cpu_sim {
class WseTileTraceScope : public PtoInstrTraceScope {
public:
    template <class Role, class... Args>
    WseTileTraceScope(std::string_view opcode, Role role, Args &&...args) :
        PtoInstrTraceScope(opcode, role, std::forward<Args>(args)...) {
        if constexpr (sizeof...(Args) >= 2) {
            if (opcode == "TLOAD" || opcode == "TSTORE") {
                active_ = true;
                begin(opcode == "TSTORE", args...);
            }
        }
    }

    ~WseTileTraceScope() {
        if (active_) wse_tile_end();
    }

private:
    template <class First, class Second, class... Rest>
    static void begin(bool write, First &first, Second &second, Rest &...) {
        if constexpr (is_global_data_v<First> && is_tile_data_v<Second>) {
            if (write) return rectangle(write, first, second);
        } else if constexpr (is_tile_data_v<First> && is_global_data_v<Second>) {
            if (!write) return rectangle(write, second, first);
        }
        wse_tile_begin(write, nullptr, 0, 0, 0, 0);
    }

    template <class Global, class Tile>
    static void rectangle(bool write, Global &global, Tile &tile) {
        if constexpr (Global::layout == Layout::ND && Tile::isRowMajor && !IsTwinType<typename Global::DType>()) {
            const auto rows = tile.GetValidRow(), columns = tile.GetValidCol();
            if (global.GetShape(0) == 1 && global.GetShape(1) == 1 && global.GetShape(2) == 1 && rows > 0 &&
                columns > 0 && rows <= global.GetShape(3) && columns <= global.GetShape(4) &&
                global.GetStride(4) == 1 && (rows == 1 || global.GetStride(3) >= columns)) {
                wse_tile_begin(
                    write, global.data(), rows, columns, global.GetStride(3), sizeof(typename Global::DType)
                );
                return;
            }
        }
        wse_tile_begin(write, nullptr, 0, 0, 0, 0);
    }
    bool active_{false};
};
}  // namespace pto::cpu_sim

// Limit the adapter to the CPU dispatcher's scope declarations.
#define PtoInstrTraceScope WseTileTraceScope
#include_next <pto/common/pto_instr.hpp>
#undef PtoInstrTraceScope
