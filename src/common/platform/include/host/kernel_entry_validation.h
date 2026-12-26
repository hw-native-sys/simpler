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

#include <stddef.h>
#include <stdint.h>

#include "call_config.h"
#include "callable.h"
#include "callable_protocol.h"
#include "kernel_pipeline_contract.h"
#include "runtime_c_api.h"
#include "task_args.h"

/**
 * Structural argument validation shared by every host-runtime component's
 * kernel-mode entries. Both platform c_api implementations (onboard and sim)
 * route through these checks, so a stub and a real implementation accept and
 * reject exactly the same arguments. Validation is side-effect free.
 * Logging stays with the callers.
 */

/* A binary buffer and its size describe one object, so they are valid only
   present-together or absent-together. */
inline bool kernel_binary_span_is_consistent(const void *binary, size_t size) {
    return (binary == nullptr) == (size == 0);
}

inline int validate_worker_capacity(const RuntimeEnv &env) noexcept {
    try {
        env.validate();
        return 0;
    } catch (const std::invalid_argument &) {
        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

inline int resolve_program_layout(const RuntimeEnv &env, WorkerLayoutPtr &layout) noexcept {
    if (const int status = validate_worker_capacity(env); status != 0) return status;
    try {
        return resolve_worker_layout_impl(env, layout, nullptr);
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

inline int validate_kernel_init_args(
    const void *ctx, int device_id, const uint8_t *aicpu_binary, size_t aicpu_size, const uint8_t *aicore_binary,
    size_t aicore_size, const uint8_t *dispatcher_binary, size_t dispatcher_size, const RuntimeEnv *runtime_env,
    uint64_t context_generation
) {
    if (ctx == nullptr || runtime_env == nullptr) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    if (device_id < 0 || context_generation == 0) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    if (!kernel_binary_span_is_consistent(aicpu_binary, aicpu_size) ||
        !kernel_binary_span_is_consistent(aicore_binary, aicore_size) ||
        !kernel_binary_span_is_consistent(dispatcher_binary, dispatcher_size)) {
        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    }
    return validate_worker_capacity(*runtime_env);
}

inline int validate_kernel_prepare_callable_args(
    const void *ctx, int32_t callable_id, const void *callable, size_t callable_size
) {
    if (ctx == nullptr || callable == nullptr) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    if (callable_id < 0 || callable_id >= MAX_REGISTERED_CALLABLE_IDS) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    if (callable_size < sizeof(ChipCallable)) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    /* ChipCallable's storage_ is CALLABLE_CHILD_ALIGN-aligned relative to the
       header, so a misaligned image puts every child at a misaligned address. */
    if (reinterpret_cast<uintptr_t>(callable) % alignof(ChipCallable) != 0) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    return 0;
}

// Pointer-only registration has no byte length. Check the wire header before
// interpreting its signature or following any storage offsets.
inline int validate_kernel_callable_header(const ChipCallable *callable, int max_signature = CHIP_MAX_SIGNATURE_ARGS) {
    try {
        validate_chip_callable_header(callable, max_signature);
        validate_callable_signature(*callable);
    } catch (...) {
        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    }
    return 0;
}

/* Validate the complete canonical flexible-array image before any code reads
   a child header or hashes/uploads bytes beyond the fixed ChipCallable header. */
inline int validate_kernel_callable_image(
    const void *callable_image, size_t callable_size, int max_signature = CHIP_MAX_SIGNATURE_ARGS
) {
    try {
        validate_chip_callable_buffer(callable_image, callable_size, max_signature);
    } catch (...) {
        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    }
    return 0;
}

// Kernel callers own tensor placement. HOST/NONE remains available to a
// host-orchestrating runtime; the runtime's bind validates that capability and
// the callable signature. This check precedes allocation and orchestration.
inline int validate_kernel_run_args(const void *args) {
    if (args == nullptr) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    const auto &call = *static_cast<const ChipStorageTaskArgs *>(args);
    if (call.tensor_count() < 0 || call.tensor_count() > CHIP_MAX_TENSOR_ARGS || call.scalar_count() < 0 ||
        call.scalar_count() > CHIP_MAX_SCALAR_ARGS) {
        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    }
    for (int i = 0; i < call.tensor_count(); ++i) {
        const auto &tensor = call.tensor(i);
        if (tensor.transfer != TensorTransfer::NONE ||
            (tensor.address_space != AddressSpace::HOST && tensor.address_space != AddressSpace::DEVICE)) {
            return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        }
    }
    return 0;
}
