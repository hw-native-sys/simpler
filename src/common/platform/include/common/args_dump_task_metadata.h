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
#include <type_traits>

#include "arg_direction.h"

using ArgsDumpArgMask = uint64_t;

// Bitmask stored with each task when orchestration selects specific
// tensor/scalar arguments for dump. Bit N corresponds to the payload argument
// index: tensors first, then scalars.
constexpr ArgsDumpArgMask ARGS_DUMP_ARG_MASK_NONE = 0;
constexpr uint32_t ARGS_DUMP_ARG_MASK_BITS = 64;
constexpr uint8_t ARGS_DUMP_RECORD_FLAG_ARG_INDEX_AMBIGUOUS = 1u << 0;

struct ArgsDumpTaskMetadata {
    ArgsDumpArgMask dump_arg_mask{ARGS_DUMP_ARG_MASK_NONE};
    ArgsDumpArgMask dump_arg_flags{ARGS_DUMP_ARG_MASK_NONE};
    uint8_t scalar_dtypes[CORE_MAX_SCALAR_ARGS]{};
};

static_assert(std::is_trivially_copyable_v<ArgsDumpTaskMetadata>);
static_assert(std::is_standard_layout_v<ArgsDumpTaskMetadata>);
static_assert(sizeof(ArgsDumpTaskMetadata) == 32);

namespace args_dump_detail {

// A trailing scalar still counts when selecting the widest active signature.
template <int32_t Capacity>
struct PackedSignature {
    static_assert(Capacity > 0);
    static constexpr int32_t kBits = 2;
    static constexpr int32_t kPerWord = 64 / kBits;
    static constexpr uint64_t kMask = (UINT64_C(1) << kBits) - 1;
    static_assert(static_cast<uint64_t>(ArgDirection::INOUT) <= kMask);

    static constexpr int32_t word(int32_t i) { return i / kPerWord; }
    static constexpr int32_t shift(int32_t i) { return (i % kPerWord) * kBits; }

    uint64_t directions[word(Capacity - 1) + 1]{};
    int32_t count{0};

    int32_t sig_count() const { return count; }
    ArgDirection sig(int32_t i) const { return static_cast<ArgDirection>((directions[word(i)] >> shift(i)) & kMask); }

    template <class CallableT>
    static PackedSignature encode(const CallableT &callable) {
        PackedSignature result{{}, callable.sig_count()};
        if (result.count < 0 || result.count > Capacity) return {{}, -1};
        for (int32_t i = 0; i < result.count; ++i) {
            const auto direction = static_cast<uint64_t>(callable.sig(i));
            if (direction > kMask) return {{}, -1};
            result.directions[word(i)] |= direction << shift(i);
        }
        return result;
    }
};

}  // namespace args_dump_detail

using ArgsDumpSignature = args_dump_detail::PackedSignature<CORE_MAX_TENSOR_ARGS>;
static_assert(std::is_trivially_copyable_v<ArgsDumpSignature> && std::is_standard_layout_v<ArgsDumpSignature>);
