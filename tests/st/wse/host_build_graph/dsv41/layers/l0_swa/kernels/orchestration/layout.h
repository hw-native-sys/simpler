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

namespace dsv41::l0_swa {
inline constexpr unsigned Cores = 120;
inline constexpr unsigned Workspace = 80;
inline constexpr unsigned OutputChain = 800;
inline constexpr unsigned Models = 1520;
inline constexpr unsigned Experts = 1640;
inline constexpr unsigned Attention = 1770;
inline constexpr unsigned Lookup = 2026;

inline bool has_engram(const ChipTaskArgs &root) {
    if (root.has_error() || root.scalar_count() ||
        (root.tensor_count() != Lookup && root.tensor_count() != Lookup + 1 && root.tensor_count() != Lookup + 104))
        throw std::invalid_argument("invalid SWA entry");
    return root.tensor_count() == Lookup + 104;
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
            throw std::invalid_argument("invalid SWA local column");
    }

    void take(Tensor &view, uint64_t length) {
        if (!length) return;
        const uint64_t start = (end_ + 127) & ~uint64_t{127};
        if (start > root_.nbytes() || length > root_.nbytes() - start)
            throw std::invalid_argument("SWA segment exceeds its local allocation");
        end_ = start + length;
        view = root_.slice(0, start, end_);
    }

    void finish() const {
        if (end_ != root_.nbytes()) throw std::invalid_argument("unused bytes in SWA local column");
    }

private:
    const Tensor &root_;
    uint64_t end_ = 0;
};
}  // namespace dsv41::l0_swa
