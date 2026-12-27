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
/**
 * ArgDirection - Argument direction enum for Callable signatures
 *
 * Defines whether each argument slot is a scalar, input tensor, output tensor,
 * or in-place (input+output) tensor.
 */

#pragma once

#include <cstdint>

enum class ArgDirection : int32_t {
    SCALAR = 0,
    IN = 1,
    OUT = 2,
    INOUT = 3,
};

// TaskArgs declares the invocation's dependence on the original value and its possible writes.
// NO_DEP is a CoreTaskArgs scheduling tag only. A Program always carries a direction.
enum class TensorArgType : uint8_t {
    INPUT = 0,
    OUTPUT = 1,
    INOUT = 2,
    OUTPUT_EXISTING = 3,
    NO_DEP = 4,
};

inline constexpr ArgDirection tensor_arg_direction(TensorArgType tag) noexcept {
    switch (tag) {
    case TensorArgType::INPUT:
        return ArgDirection::IN;
    case TensorArgType::OUTPUT:
    case TensorArgType::OUTPUT_EXISTING:
        return ArgDirection::OUT;
    case TensorArgType::INOUT:
        return ArgDirection::INOUT;
    default:
        return ArgDirection::SCALAR;
    }
}

inline constexpr int CORE_MAX_TENSOR_ARGS = 32;
inline constexpr int CHIP_MAX_TENSOR_ARGS = 256;
inline constexpr int CORE_MAX_SCALAR_ARGS = 16;
inline constexpr int CHIP_MAX_SCALAR_ARGS = 128;
// Each declared tensor or scalar occupies one direction in the default chip signature.
inline constexpr int CHIP_MAX_SIGNATURE_ARGS = CHIP_MAX_TENSOR_ARGS + CHIP_MAX_SCALAR_ARGS;
inline constexpr uint32_t CALLABLE_ALIGN = 64;

// L0 (Arg<>) capacity aliases. Kept next to the CORE_MAX_* source so size-only
// consumers (e.g. dispatch_payload.h) need not include types.h.
#define MAX_TENSOR_ARGS CORE_MAX_TENSOR_ARGS
#define MAX_SCALAR_ARGS CORE_MAX_SCALAR_ARGS

// Minimum alignment floor of a child kernel binary's device address within a
// ChipCallable, and alignment of ChipCallable::storage_ itself. A child
// binary's device address is
//   chip_dev + offsetof(ChipCallable, storage_) + child_offset(i)
//            + CoreCallable::binary_data_offset()
// Each onboard child records a power-of-two binary_align_ (>= CALLABLE_CHILD_ALIGN)
// from the ELF .text sh_addralign. The packer pads the total code offset to
// binary_align_. A child without extracted alignment keeps the storage floor
// for packing, but cannot be uploaded onboard.
// Keeping CALLABLE_CHILD_ALIGN >= alignof(CoreCallable) (8, from uint64
// resolved_addr_) ensures aligning storage_ and every child binary to at least
// this floor never weakens CoreCallable reference alignment or a5 SIMT fetches.
inline constexpr uint32_t CALLABLE_CHILD_ALIGN = 16;
inline constexpr uint32_t CALLABLE_BINARY_ALIGN_UNKNOWN = 0;
inline constexpr uint32_t CALLABLE_MAX_BINARY_ALIGN = 1U << 20;

inline constexpr bool is_valid_callable_binary_align(uint32_t align) {
    return align >= CALLABLE_CHILD_ALIGN && align <= CALLABLE_MAX_BINARY_ALIGN && (align & (align - 1)) == 0;
}

static inline uint32_t callable_align_up(uint32_t size) { return (size + CALLABLE_ALIGN - 1) & ~(CALLABLE_ALIGN - 1); }

inline const char *arg_direction_name(ArgDirection d) {
    switch (d) {
    case ArgDirection::SCALAR:
        return "SCALAR";
    case ArgDirection::IN:
        return "IN";
    case ArgDirection::OUT:
        return "OUT";
    case ArgDirection::INOUT:
        return "INOUT";
    default:
        return "UNKNOWN";
    }
}
