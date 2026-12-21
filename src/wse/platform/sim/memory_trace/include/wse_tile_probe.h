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

// Active indexed lanes may repeat an address. A null layout and zero lanes
// denote an empty transfer. UINT64_MAX requests CPU observation.
struct WseTileSpan {
    uintptr_t address;
    uint64_t bytes;
};

// A regular transfer has a single descriptor. Strides are in bytes.
// The packed minor dimension uses element_bits within each line.
struct WseTileLayout {
    uintptr_t address;
    uint64_t rows, columns, element_bits, row_stride, column_stride;
    bool row_major;
};

#ifdef __CPU_SIM
// Capture-only kernel ABI. The client checks this symbol on the invoked ELF,
// including kernels which contain no PTO instructions.
extern "C" {
[[gnu::used, gnu::visibility("default")]] inline unsigned char wse_pto_transfer_probe = 1;

[[gnu::noipa, gnu::used, gnu::visibility("default")]] inline void
wse_pto_begin(const char *opcode, const WseTileSpan *spans, uint64_t count, const WseTileLayout *layout) {
    asm volatile("" : : "r"(opcode), "r"(spans), "r"(count), "r"(layout) : "memory");
}
[[gnu::noipa, gnu::used, gnu::visibility("default")]] inline void wse_pto_end() { asm volatile("" ::: "memory"); }
}
#endif

#if defined(__CPU_SIM) && defined(PTO_CPU_SIM_TARGET_LINX)
#include <pto/cpu/linx/fragments.hpp>

// A nonempty range bounds all operand objects, including fragment parents.
// The client only suspends checks when the range misses every WSE window.
extern "C" [[gnu::noipa, gnu::used, gnu::visibility("default")]] inline void
wse_pto_body(uintptr_t first, uintptr_t last) {
    asm volatile("" : : "r"(first), "r"(last) : "memory");
}

namespace pto {
PTO_CPU_TARGET_NAMESPACE_BEGIN
namespace wse_compute {
using namespace linx_cpu;

struct Objects {
    uintptr_t first = UINTPTR_MAX, last = 0;

    template <class T>
    void include(const T &value) {
        const auto address = reinterpret_cast<uintptr_t>(std::addressof(value));
        first = std::min(first, address);
        last = std::max(last, address + sizeof(T));
    }

    template <class T>
    bool add(const T &value) {
        if constexpr (std::is_same_v<T, linx_cpu::NoOperand>) return true;
        if constexpr (is_any_tile_data_v<T> || is_global_data_v<T> || std::is_arithmetic_v<T> ||
                      linx_cpu::type_traits<T>::TypeCode >= 0 || std::is_same_v<T, predicate::GPRMask>) {
            include(value);
            return true;
        }
        return false;
    }
    template <class S>
    bool add(const PredicateTile<S> &value) {
        include(value);
        return true;
    }
    template <class P, class S, class E>
    bool add(const ReadFragment<P, S, E> &value) {
        include(value);
        return add(value.source);
    }
};

struct Body {
    bool active;
    template <class... T>
    explicit Body(const T &...args) {
        Objects objects;
        active = (!currentCore || currentCore->memory.empty()) && (objects.add(args) && ...);
        if (active) wse_pto_body(objects.first, objects.last);
    }
    Body(const Body &) = delete;
    ~Body() {
        if (active) wse_pto_body(0, 0);
    }
};

// Route arithmetic helpers through the same scope without duplicating the
// public overload sets, compile-time checks or operand evaluation.
#define WSE_TILE_COMPUTE(name)                             \
    template <auto... Attr, class... T>                    \
    void name(T &&...args) {                               \
        Body body(args...);                                \
        linx_cpu::name<Attr...>(std::forward<T>(args)...); \
    }

WSE_TILE_COMPUTE(unary)
WSE_TILE_COMPUTE(binary)
WSE_TILE_COMPUTE(scalar)
WSE_TILE_COMPUTE(fma)
WSE_TILE_COMPUTE(convert)
WSE_TILE_COMPUTE(compare)
WSE_TILE_COMPUTE(compareScalar)
WSE_TILE_COMPUTE(assignCompareGpr)
WSE_TILE_COMPUTE(select)
WSE_TILE_COMPUTE(selectScalar)
WSE_TILE_COMPUTE(broadcast)
WSE_TILE_COMPUTE(expand)
WSE_TILE_COMPUTE(reduce)
WSE_TILE_COMPUTE(fillDimensions)
WSE_TILE_COMPUTE(sequence)
WSE_TILE_COMPUTE(gprToTile)
WSE_TILE_COMPUTE(triangle)
WSE_TILE_COMPUTE(permute)
WSE_TILE_COMPUTE(shuffle)
WSE_TILE_COMPUTE(pack)
WSE_TILE_COMPUTE(unpack)
WSE_TILE_COMPUTE(gather)
WSE_TILE_COMPUTE(scatter)
WSE_TILE_COMPUTE(matrix)

// These two helpers are defined inside vector.hpp alongside their callers.
// Keep the original overloads available under linx_cpu before adding probes.
template <int Op, class D, class A, class B>
void logical(D &, A &, B &, unsigned, unsigned, unsigned);
template <class D, class A, class B>
void selectWords(D &, predicate::GPRMask, bool, A &, B &);
}  // namespace wse_compute

namespace linx_cpu {
using wse_compute::logical;
using wse_compute::selectWords;
}  // namespace linx_cpu

namespace wse_compute {
template <int Op, class D, class A, class B>
    requires(PredicateShape<part_t<A>> || PredicateShape<part_t<B>>)
void logical(D &dst, A &a, B &b, unsigned cols, unsigned rows, unsigned pitch) {
    Body body(dst, a, b);
    linx_cpu::logical<Op>(dst, a, b, cols, rows, pitch);
}

template <class D, class A, class B>
    requires is_any_tile_data_v<D>
void selectWords(D &dst, predicate::GPRMask mask, bool two, A &a, B &b) {
    Body body(dst, a, b);
    linx_cpu::selectWords(dst, mask, two, a, b);
}
}  // namespace wse_compute
PTO_CPU_TARGET_NAMESPACE_END
}  // namespace pto

#define linx_cpu wse_compute
#define TLEA wse_linx_lea
#include <pto/cpu/linx/vector.hpp>
#undef TLEA
// Qualify the unqualified matrix dispatch so NoOperand cannot select
// the original helper through argument-dependent lookup.
#define matrix wse_compute::matrix
#include <pto/cpu/linx/matrix.hpp>
#undef matrix
#undef linx_cpu

namespace pto {
PTO_CPU_TARGET_NAMESPACE_BEGIN
// LINX implements TLEA directly in the public overload.
template <Writable D, Readable S>
void TLEA(D &&dst, S &&src, unsigned element_bits) {
    wse_compute::Body body(dst, src);
    wse_linx_lea(std::forward<D>(dst), std::forward<S>(src), element_bits);
}

namespace linx_cpu {
using wse_compute::arithmeticOperands;
using wse_compute::arithmeticType;
using wse_compute::executeGemv;
using wse_compute::executeMatrix;
using wse_compute::loadShared;
using wse_compute::moveShared;
using wse_compute::optionOperand;
using wse_compute::vectorLayout;
}  // namespace linx_cpu

// TMOV and TEXTRACT dispatch from memory.hpp. Keep the nested copy in
// moveShared inside the same probe.
namespace wse_traced_memory {
using wse_compute::Body;
WSE_TILE_COMPUTE(copy)
WSE_TILE_COMPUTE(sharedExtract)
WSE_TILE_COMPUTE(moveShared)
}  // namespace wse_traced_memory
#undef WSE_TILE_COMPUTE
PTO_CPU_TARGET_NAMESPACE_END
}  // namespace pto
#endif
