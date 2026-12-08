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
#include <pto/cpu/linx/vector.hpp>
#include <type_traits>
#include <utility>
#include "wse_tile_probe.h"

namespace pto {
PTO_CPU_TARGET_NAMESPACE_BEGIN
namespace wse_traced_memory {
using namespace linx_cpu;

// LINX can mask, pad, gather or revisit bytes. Let the native collector observe the actual operands.
struct Scope {
    explicit Scope(const char *op) { wse_pto_begin(op, nullptr, 0, 0, 0, 0); }
    ~Scope() { wse_pto_end(); }
};

// Preload the implementation above, then intercept only the dispatch from the public overloads below.
// Calls inside upstream helpers (for example loadShared calling load) stay within the same scope.
#define WSE_TRACE_LINX_TRANSFER(helper, opcode)                   \
    template <auto... Config, class... Args>                      \
    void helper(Args &&...args) {                                 \
        Scope scope(opcode);                                      \
        linx_cpu::helper<Config...>(std::forward<Args>(args)...); \
    }
WSE_TRACE_LINX_TRANSFER(load, "TLOAD")
WSE_TRACE_LINX_TRANSFER(weightLoad, "TLOAD")
WSE_TRACE_LINX_TRANSFER(loadShared, "TLOAD")
WSE_TRACE_LINX_TRANSFER(store, "TSTORE")
WSE_TRACE_LINX_TRANSFER(memoryPopcount, "MSCATTER_POPC")
#undef WSE_TRACE_LINX_TRANSFER

template <int Pad, class D, class G, class I, class M>
void memoryGather(D &dst, const G &src, const I &indices, const M &mask, IndexedByteRange range) {
    Scope scope(std::is_same_v<M, linx_cpu::NoOperand> ? "MGATHER" : "MGATHER_MASK");
    linx_cpu::memoryGather<Pad>(dst, src, indices, mask, range);
}

template <class G, class S, class I, class M>
void memoryScatter(G &dst, const S &src, const I &indices, const M &mask, IndexedByteRange range) {
    Scope scope(std::is_same_v<M, linx_cpu::NoOperand> ? "MSCATTER" : "MSCATTER_MASK");
    linx_cpu::memoryScatter(dst, src, indices, mask, range);
}

template <class... Args>
void memoryAtomic(const char *op, Args &&...args) {
    Scope scope(op);
    linx_cpu::memoryAtomic(op, std::forward<Args>(args)...);
}
}  // namespace wse_traced_memory
PTO_CPU_TARGET_NAMESPACE_END
}  // namespace pto

#define linx_cpu wse_traced_memory
#include_next <pto/cpu/linx/memory.hpp>
#undef linx_cpu
