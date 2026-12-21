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
#include <vector>
#include "wse_tile_probe.h"

namespace pto {
PTO_CPU_TARGET_NAMESPACE_BEGIN
namespace wse_traced_memory {
using namespace linx_cpu;
using linx_cpu::NoOperand;

// The collector consumes the descriptor or spans synchronously at entry.
struct Scope {
    Scope(const char *op, const WseTileSpan *spans = nullptr, uint64_t count = 0) {
        wse_pto_begin(op, spans, count, nullptr);
    }
    Scope(const char *op, const WseTileLayout &layout) { wse_pto_begin(op, nullptr, 0, &layout); }
    Scope(const Scope &) = delete;
    ~Scope() { wse_pto_end(); }
};

// User-defined GlobalMemoryView accessors can have side effects. Only LINX may evaluate them.
template <class G, class T>
Scope transfer(const char *op, const G &, const T &, bool) {
    return {op, nullptr, UINT64_MAX};
}

template <is_global_data_v G, class T>
Scope transfer(const char *op, const G &gm, const T &tile, bool active) {
    if (!active) return {op};
    shape(tile);
    const size_t rows = validRows(tile), cols = validCols(tile);
    checkTransferShape(gm, rows, cols);
    if (!rows || !cols) return {op};

    // Synthetic LINX mappings can translate individual lanes to independent buffers.
    if (currentCore && !currentCore->memory.empty()) return {op, nullptr, UINT64_MAX};
    const auto address = reinterpret_cast<uintptr_t>(gm.data());
    return {
        op,
        WseTileLayout{address, rows, cols, bits<dtype_t<G>>, gm.GetStrideBytes(3), gm.GetStrideBytes(4), G::isRowMajor}
    };
}

// Shared non-producers still enter LINX to publish their participation.
template <int Mask>
bool producer() {
    return Mask && (!currentCore || (Mask & (8u >> threadIndex())));
}

template <int Mask = 15, class D, class G>
void load(D &dst, const G &src) {
    auto scope = transfer("TLOAD", src, dst, producer<Mask>());
    Body body(dst, src);
    linx_cpu::load<Mask>(dst, src);
}

template <int Mask, class D, class Desc, class G>
void loadShared(D &dst, Desc &desc, const G &src) {
    if constexpr (WriteView<Desc>) {
        Scope scope("TLOAD", nullptr, UINT64_MAX);
        linx_cpu::loadShared<Mask>(dst, desc, src);
    } else {
        auto scope = transfer("TLOAD", src, dst, producer<Mask>());
        Body body(dst, desc, src);
        linx_cpu::loadShared<Mask>(dst, desc, src);
    }
}

template <WeightLayoutEnum Layout, int Mask, class D, class G>
void weightLoad(D &dst, const G &src, WeightTLOADParams params) {
    Scope scope("TLOAD", nullptr, producer<Mask>() ? UINT64_MAX : 0);
    linx_cpu::weightLoad<Layout, Mask>(dst, src, params);
}

template <int Mask = 15, class G, class S>
void store(G &dst, const S &src) {
    auto scope = transfer("TSTORE", dst, src, Mask & (8u >> threadIndex()));
    Body body(dst, src);
    linx_cpu::store<Mask>(dst, src);
}

// Indexed displacements count bytes. A packed pair consumes one index and repeats remain separate requests.
template <class I, class M>
Scope indexed(
    const char *op, const void *base, size_t width, const I &indices, const M &mask, IndexedByteRange range,
    unsigned rows, unsigned cols
) {
    shape(indices);
    if (rows > unsigned(validRows(indices)) || cols > unsigned(validCols(indices))) return {op};
    if constexpr (!std::is_same_v<M, NoOperand>) {
        if (validRows(mask) != validRows(indices) || validCols(mask) != validCols(indices)) return {op};
    }
    std::vector<WseTileSpan> spans;
    spans.reserve(size_t(rows) * cols);
    for (unsigned r = 0; r < rows; ++r) {
        for (unsigned c = 0; c < cols; ++c) {
            if constexpr (!std::is_same_v<M, NoOperand>) {
                if (!indexedMaskActive(mask, r, c)) continue;
            }
            const auto offset = byteDisplacement(indices, r, c);
            spans.push_back({indexedAddress(base, offset, range, width), width});
        }
    }
    return {op, spans.data(), spans.size()};
}

template <class G, class I, class M>
Scope indexed_view(const char *op, const G &gm, const I &indices, const M &mask, IndexedByteRange range) {
    if constexpr (is_global_data_v<G>) {
        return indexed(op, gm.data(), sizeof(dtype_t<G>), indices, mask, range, validRows(indices), validCols(indices));
    } else {
        return {op, nullptr, UINT64_MAX};
    }
}

template <int Pad, class D, class G, class I, class M>
void memoryGather(D &dst, const G &src, const I &indices, const M &mask, IndexedByteRange range) {
    const char *op = std::is_same_v<M, NoOperand> ? "MGATHER" : "MGATHER_MASK";
    auto scope = indexed_view(op, src, indices, mask, range);
    Body body(dst, src, indices, mask);
    linx_cpu::memoryGather<Pad>(dst, src, indices, mask, range);
}

template <class G, class S, class I, class M>
void memoryScatter(G &dst, const S &src, const I &indices, const M &mask, IndexedByteRange range) {
    const char *op = std::is_same_v<M, NoOperand> ? "MSCATTER" : "MSCATTER_MASK";
    auto scope = indexed_view(op, dst, indices, mask, range);
    Body body(dst, src, indices, mask);
    linx_cpu::memoryScatter(dst, src, indices, mask, range);
}

// Static valid dimensions override the requested atomic rectangle independently on each axis.
template <class I, class T>
Scope atomic_scope(
    const char *op, uint64_t base, size_t width, const I &indices, const T &shape_tile, unsigned cols, unsigned rows,
    IndexedByteRange range
) {
    if constexpr (T::ValidRow != DYNAMIC) rows = validRows(shape_tile);
    if constexpr (T::ValidCol != DYNAMIC) cols = validCols(shape_tile);
    return indexed(op, reinterpret_cast<const void *>(base), width, indices, noOperand, range, rows, cols);
}

template <class D, class I, class V, class E = NoOperand>
void memoryAtomic(
    const char *op, D &dst, uint64_t base, const I &indices, const V &operand, unsigned cols, unsigned rows,
    IndexedByteRange range, const E &expected = noOperand
) {
    const auto &shape_tile = [&]() -> const auto & {
        if constexpr (std::is_same_v<plain_t<D>, NoOperand>) return operand;
        else return dst;
    }();
    auto scope = atomic_scope(op, base, sizeof(dtype_t<V>), indices, shape_tile, cols, rows, range);
    Body body(dst, indices, operand, expected);
    linx_cpu::memoryAtomic(op, dst, base, indices, operand, cols, rows, range, expected);
}

template <class I>
void memoryPopcount(uint64_t base, const I &indices, unsigned cols, unsigned rows, IndexedByteRange range) {
    auto scope = atomic_scope("MSCATTER_POPC", base, sizeof(uint32_t), indices, indices, cols, rows, range);
    Body body(indices);
    linx_cpu::memoryPopcount(base, indices, cols, rows, range);
}
}  // namespace wse_traced_memory
PTO_CPU_TARGET_NAMESPACE_END
}  // namespace pto

// Only public overloads dispatch through the probes. LINX helper calls stay inside the same scope.
#define linx_cpu wse_traced_memory
#include_next <pto/cpu/linx/memory.hpp>
#undef linx_cpu
