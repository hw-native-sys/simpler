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

#include "orchestration_api.h"

#include <array>
#include <stdexcept>

namespace dsv41::l2_c2_full {
inline constexpr unsigned Cores = 120;
inline constexpr unsigned Workspace = 80;
inline constexpr unsigned Pool = 360;
inline constexpr unsigned OutputChain = 801;
inline constexpr unsigned Models = 1521;
inline constexpr unsigned Experts = 1641;
inline constexpr unsigned Index = 1771;

struct Signature {
    unsigned start;
    bool engram;
    bool remapped;
    bool large() const { return start == 131064; }
    unsigned cache() const { return Index + (start == 1 ? 24 + remapped : 360); }
    unsigned attention() const { return cache() + (large() ? 67 : 68); }
    unsigned scan() const { return attention() + 192 + 8 * lanes(); }
    unsigned lanes() const { return start == 1 ? 1 : 4; }
    unsigned scan_count() const { return start == 1 ? (remapped ? 96 : 94) : 200; }
    unsigned scan_end() const { return scan() + scan_count(); }
    int tensors() const { return static_cast<int>(scan_end() + (engram ? 104 : 0) + 2 * remapped); }
};

inline Signature signature(const ChipTaskArgs &root) {
    if (root.has_error() || root.scalar_count() || root.tensor_count() <= int(Pool))
        throw std::invalid_argument("invalid C2 Full entry");
    const auto &home = root.tensor(Pool).ref();
    if (home.dtype != DataType::UINT8 || home.ndims != 2 || home.shapes[1] != 320 ||
        (home.shapes[0] != 256 && home.shapes[0] != 640 && home.shapes[0] != 65536) || home.strides[0] != 320 ||
        home.strides[1] != 1)
        throw std::invalid_argument("invalid C2 Full pool");
    const unsigned start = home.shapes[0] == 65536 ? 131064 : home.shapes[0] == 640 ? 1023 : 1;
    const Signature s{start, root.tensor_count() == 2261, root.tensor_count() == 2162};
    if ((s.start != 1 && (s.engram || s.remapped)) || root.tensor_count() != s.tensors())
        throw std::invalid_argument("unexpected C2 Full field count");
    return s;
}

class CoreSegments {
public:
    CoreSegments(const Tensor &root, unsigned core) :
        root_(root) {
        const auto window = rt_wse_local_sram(core);
        const auto address = root.buffer.addr + root.start_offset;
        if (root.dtype != DataType::UINT8 || root.ndims != 1 || root.strides[0] != 1 || address < window.base ||
            address - window.base > window.bytes || root.nbytes() > window.bytes - (address - window.base) ||
            (address - window.base) % 128 != 0)
            throw std::invalid_argument("invalid C2 Full local column");
    }

    void take(Tensor &view, uint64_t length) {
        if (!length) return;
        const uint64_t start = (end_ + 127) & ~uint64_t{127};
        if (start > root_.nbytes() || length > root_.nbytes() - start)
            throw std::invalid_argument("C2 Full segment exceeds its local allocation");
        end_ = start + length;
        view = root_.slice(0, start, end_);
    }

    void finish() const {
        if (end_ != root_.nbytes()) throw std::invalid_argument("unused bytes in C2 Full local column");
    }

private:
    const Tensor &root_;
    uint64_t end_ = 0;
};
}  // namespace dsv41::l2_c2_full
