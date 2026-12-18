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

namespace dsv41 {
inline constexpr unsigned CoreBits = 5;
inline constexpr unsigned CoreCapacity = 1u << CoreBits;
inline constexpr unsigned CoresPerWord = 64 / CoreBits;
constexpr unsigned core_words(unsigned count) { return (count + CoresPerWord - 1) / CoresPerWord; }

// Inverse of host_binding.pack_cores. Only deployment and group membership
// use physical IDs. Tensor order and numerical ranks stay logical.
constexpr unsigned unpack_core(uint64_t word, unsigned block) {
    return static_cast<unsigned>((word >> (CoreBits * (block % CoresPerWord))) & (CoreCapacity - 1));
}

inline unsigned core_at(const ChipTaskArgs &args, unsigned first_word, unsigned block) {
    return unpack_core(args.scalar<uint64_t>(first_word + block / CoresPerWord), block);
}
}  // namespace dsv41
