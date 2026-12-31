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

// Task and Graph sources store two bit sets in argument order, followed by
// the scalar types in scalar order. Only the offset is part of the task image.
struct ArgsDumpSourceView {
    const uint64_t *selection{nullptr};
    const uint64_t *ambiguity{nullptr};
    const uint8_t *scalar_dtypes{nullptr};
    uint32_t mask_words{0};
    uint32_t scalar_count{0};
};

#if defined(__CCE_AICORE__)
#define SIMPLER_DUMP_AICORE [aicore]
#else
#define SIMPLER_DUMP_AICORE
#endif

SIMPLER_DUMP_AICORE inline constexpr uint64_t args_dump_mask_words(uint64_t count) { return (count + 63) / 64; }

SIMPLER_DUMP_AICORE inline constexpr uint64_t args_dump_source_bytes(int32_t tensors, int32_t scalars) {
    if (tensors < 0 || scalars < 0) return 0;
    const uint64_t words = args_dump_mask_words(static_cast<uint64_t>(tensors) + scalars);
    return (2 * words + (static_cast<uint64_t>(scalars) + 7) / 8) * sizeof(uint64_t);
}

#if !defined(__CCE_AICORE__)
inline bool args_dump_source_matches(int32_t tensors, int32_t scalars, const ArgsDumpSourceView &view) {
    return tensors >= 0 && scalars >= 0 && view.mask_words &&
           view.mask_words == args_dump_mask_words(static_cast<uint64_t>(tensors) + scalars) &&
           view.scalar_count == static_cast<uint32_t>(scalars) && view.selection && view.ambiguity &&
           (!scalars || view.scalar_dtypes);
}

inline bool write_args_dump_source(
    void *base, uint64_t capacity, uint32_t offset, int32_t tensors, int32_t scalars, const ArgsDumpSourceView &view,
    uint32_t &out_offset
) {
    const uint64_t bytes = args_dump_source_bytes(tensors, scalars);
    if (base == nullptr || !offset || offset % alignof(uint64_t) || offset > capacity || bytes > capacity - offset ||
        !args_dump_source_matches(tensors, scalars, view))
        return false;
    auto *data = static_cast<uint8_t *>(base) + offset;
    const uint64_t mask_bytes = view.mask_words * sizeof(uint64_t);
    __builtin_memcpy(data, view.selection, mask_bytes);
    __builtin_memcpy(data + mask_bytes, view.ambiguity, mask_bytes);
    if (scalars) __builtin_memcpy(data + 2 * mask_bytes, view.scalar_dtypes, scalars);
    const uint64_t used = 2 * mask_bytes + scalars;
    __builtin_memset(data + used, 0, bytes - used);
    out_offset = offset;
    return true;
}

#endif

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
    uint32_t word_offset{0};  // Registration-owned words when count exceeds inline capacity.

    int32_t sig_count() const { return count; }
    ArgDirection sig(int32_t i) const { return static_cast<ArgDirection>((directions[word(i)] >> shift(i)) & kMask); }

    // The destination holds ceil(sig_count / kPerWord) zeroed words.
    template <class CallableT>
    static bool pack(const CallableT &callable, uint64_t *words) {
        for (int32_t i = 0; i < callable.sig_count(); ++i) {
            const auto direction = static_cast<uint64_t>(callable.sig(i));
            if (direction > kMask) return false;
            words[word(i)] |= direction << shift(i);
        }
        return true;
    }

    template <class CallableT>
    static PackedSignature encode(const CallableT &callable) {
        PackedSignature result{{}, callable.sig_count()};
        if (result.count < 0 || result.count > Capacity || !pack(callable, result.directions)) return {{}, -1};
        return result;
    }
};

}  // namespace args_dump_detail

using ArgsDumpSignature = args_dump_detail::PackedSignature<CORE_MAX_TENSOR_ARGS>;
static_assert(std::is_trivially_copyable_v<ArgsDumpSignature> && std::is_standard_layout_v<ArgsDumpSignature>);

SIMPLER_DUMP_AICORE inline constexpr uint64_t args_dump_signature_words(int32_t count) {
    return (static_cast<uint64_t>(count) + ArgsDumpSignature::kPerWord - 1) / ArgsDumpSignature::kPerWord;
}

#undef SIMPLER_DUMP_AICORE

struct ArgsDumpBoundTask {
    const uint64_t *directions;
    int32_t count;
    ArgsDumpSourceView source;
    int32_t sig_count() const { return count; }
    ArgDirection sig(int32_t i) const {
        return static_cast<ArgDirection>(
            (directions[ArgsDumpSignature::word(i)] >> ArgsDumpSignature::shift(i)) & ArgsDumpSignature::kMask
        );
    }
};
