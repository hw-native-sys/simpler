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
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace wse {
struct CollectiveMember {
    uint32_t device_id, core_id;
};

// Each Core receives its own rank and the same ordered physical members.
template <size_t N>
struct CollectiveGroup {
    static_assert(N > 0 && N <= UINT32_MAX);
    uint32_t local_rank;
    std::array<CollectiveMember, N> members;

    constexpr uint32_t size() const { return N; }
    constexpr uint32_t rank() const { return local_rank; }
    constexpr CollectiveMember member(uint32_t i) const {
        if (i >= N) throw std::invalid_argument("Invalid collective rank");
        return members[i];
    }
};
}  // namespace wse
