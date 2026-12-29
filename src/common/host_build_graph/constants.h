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

#include <stdint.h>

#define CHIP_ALIGN_SIZE 64        // Cache line alignment
#define PACKED_OUTPUT_ALIGN 1024  // Each output in packed buffer aligned to 1024B; gap is padding
#define CHIP_ALIGN_UP(x, align) (((x) + (align) - 1) & ~((align) - 1))

// One cache line keeps an empty Kernel's args pointer valid.
inline constexpr uint64_t kernel_argument_words(uint32_t tensors, uint32_t scalars, uint32_t tail_words = 0) {
    constexpr uint64_t line = CHIP_ALIGN_SIZE / sizeof(uint64_t);
    const uint64_t words = uint64_t{tensors} + scalars + tail_words;
    return words == 0 ? line : CHIP_ALIGN_UP(words, line);
}

// Each vector occupies its reserved span, including any tail space for a predicate.
struct KernelArgumentVector {
    uint64_t *tensor_addresses;
    uint64_t *scalars;
    uint64_t *next;

    KernelArgumentVector() = default;
    KernelArgumentVector(uint64_t *begin, uint32_t tensors, uint32_t scalars, uint32_t tail_words = 0) :
        tensor_addresses(begin),
        scalars(begin + tensors),
        next(begin + kernel_argument_words(tensors, scalars, tail_words)) {}

    void write_tensor_addresses(uint64_t first, uint64_t stride) const {
        for (auto *slot = tensor_addresses; slot != scalars; ++slot, first += stride)
            *slot = first;
    }

    void copy_scalars(const uint64_t *values, uint32_t count) const {
        if (count) __builtin_memcpy(scalars, values, count * sizeof(uint64_t));
    }

    void clear_padding(uint32_t scalar_count) const {
        auto *padding = scalars + scalar_count;
        if (padding != next) __builtin_memset(padding, 0, (next - padding) * sizeof(uint64_t));
    }
};

// The same word cursor measures a layout and bounds each pass that fills it.
// A failed reservation leaves both the cursor and the caller's view untouched.
struct KernelArgumentPool {
    uint64_t capacity;
    uint64_t used{0};

    [[nodiscard]] bool reserve(uint32_t tensors, uint32_t scalars, uint32_t tail_words = 0) {
        const uint64_t words = kernel_argument_words(tensors, scalars, tail_words);
        if (used % (CHIP_ALIGN_SIZE / sizeof(uint64_t)) || used > capacity || words > capacity - used) return false;
        used += words;
        return true;
    }

    [[nodiscard]] bool
    reserve(uint64_t *base, KernelArgumentVector &args, uint32_t tensors, uint32_t scalars, uint32_t tail_words = 0) {
        const uint64_t start = used;
        if (!base || reinterpret_cast<uintptr_t>(base) % CHIP_ALIGN_SIZE || !reserve(tensors, scalars, tail_words))
            return false;
        args = KernelArgumentVector(base + start, tensors, scalars, tail_words);
        return true;
    }

    bool full() const { return used == capacity; }
};
