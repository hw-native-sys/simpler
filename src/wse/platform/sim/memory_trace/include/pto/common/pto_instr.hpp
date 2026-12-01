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
#include <pto/cpu/tile_offsets.hpp>
#include <pto/cpu/trace.hpp>
#include "wse_tile_probe.h"

namespace pto::cpu_sim {
class WsePtoTraceScope : public PtoInstrTraceScope {
public:
    template <class Role, class... Args>
    WsePtoTraceScope(const char *entry_name, std::string_view implementation, Role role, Args &&...args) :
        PtoInstrTraceScope(implementation, role, std::forward<Args>(args)...) {
        const std::string_view entry(entry_name);
        if constexpr (sizeof...(Args) >= 2) {
            if (entry == "TLOAD" || entry == "TSTORE" || entry == "TSTORE_FP" || entry == "MGATHER" ||
                entry == "MSCATTER") {
                active_ = true;
                begin(entry_name, args...);
            }
        }
    }

    ~WsePtoTraceScope() {
        if (active_) wse_pto_end();
    }

private:
    template <class First, class Second, class... Rest>
    static void begin(const char *entry, First &first, Second &second, Rest &...) {
        if constexpr (is_global_data_v<First> && is_tile_data_v<Second>) {
            if (std::string_view(entry) != "MSCATTER") return rectangle(entry, first, second);
        } else if constexpr (is_tile_data_v<First> && is_global_data_v<Second>) {
            if (std::string_view(entry) != "MGATHER") return rectangle(entry, second, first);
        }
        wse_pto_begin(entry, nullptr, 0, 0, 0, 0);
    }

    // Supply a logical footprint when the external tensor is a two-dimensional ND view.
    // Indexed, packed and other layouts still have a scope for their actual machine accesses.
    template <class Global, class Tile>
    static void rectangle(const char *entry, Global &global, Tile &tile) {
        if constexpr (Global::layout == Layout::ND && !IsTwinType<typename Global::DType>() &&
                      !IsVecTransferLayoutSwapped<Global, Tile>()) {
            const auto rows = tile.GetValidRow(), columns = tile.GetValidCol();
            if (global.GetShape(0) == 1 && global.GetShape(1) == 1 && global.GetShape(2) == 1 && rows > 0 &&
                columns > 0 && rows <= global.GetShape(3) && columns <= global.GetShape(4) &&
                global.GetStride(4) == 1 && (rows == 1 || global.GetStride(3) >= columns)) {
                wse_pto_begin(entry, global.data(), rows, columns, global.GetStride(3), sizeof(typename Global::DType));
                return;
            }
        }
        wse_pto_begin(entry, nullptr, 0, 0, 0, 0);
    }
    bool active_{false};
};
}  // namespace pto::cpu_sim

// The dispatcher names the implementation; __func__ identifies the public API, including TSTORE_FP.
#define _pto_instr_trace_scope(...) _pto_instr_trace_scope(__func__, __VA_ARGS__)
#define PtoInstrTraceScope WsePtoTraceScope
#include_next <pto/common/pto_instr.hpp>
#undef PtoInstrTraceScope
#undef _pto_instr_trace_scope
