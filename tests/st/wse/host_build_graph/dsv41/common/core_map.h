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
#include <stdexcept>
#include "orchestration_api.h"

namespace dsv41 {
inline constexpr unsigned ReticleCount = 4;
inline constexpr unsigned LogicalCoresPerRegion = 30;
inline constexpr unsigned PhysicalCoresPerRegion = 36;

constexpr unsigned region_owner(unsigned region, unsigned local) { return region * LogicalCoresPerRegion + local; }

constexpr unsigned interleaved_owner(unsigned rank) { return region_owner(rank % ReticleCount, rank / ReticleCount); }

constexpr unsigned physical_core_id(unsigned owner) {
    if (owner >= 120) throw std::invalid_argument("logical owner outside DSv4.1 range");
    return owner / LogicalCoresPerRegion * PhysicalCoresPerRegion + owner % LogicalCoresPerRegion;
}

inline constexpr unsigned PhysicalCoreBits = 8;
inline constexpr unsigned PhysicalCoreCount = 144;
inline constexpr unsigned CoresPerWord = sizeof(uint64_t);
constexpr unsigned core_words(unsigned count) { return (count + CoresPerWord - 1) / CoresPerWord; }

template <class Args>
inline unsigned physical_core_id(const Args &args, unsigned first_word, unsigned index, unsigned owner) {
    if (unsigned(args.scalar_count()) <= first_word + index / CoresPerWord) return physical_core_id(owner);
    const auto word = args.template scalar<uint64_t>(first_word + index / CoresPerWord);
    const auto core = static_cast<unsigned>((word >> (PhysicalCoreBits * (index % CoresPerWord))) & 0xffu);
    if (core >= PhysicalCoreCount) throw std::invalid_argument("physical Core outside DSv4.1 range");
    return core;
}
}  // namespace dsv41
