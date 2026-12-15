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
// The active binding and completion state live in the AICPU DSO. Sim invokes
// these same C symbols through dlsym instead of creating a second Host copy.
#include "aicpu/device_run_result_base_aicpu.h"

#include "aicpu/native_invocation_completion.h"
#include "aicpu/device_run_result_aicpu.h"

namespace {
NativeInvocationCompletion g_native_completion;
NativeInvocationResultStorage *g_native_storage{nullptr};
uint32_t *g_success_flag{nullptr};
}  // namespace

extern "C" int32_t aicpu_begin_native_invocation(int32_t callbacks, uint64_t region_base) {
    // Called by the entry gate's sole initializer after prior physical exit.
    if (callbacks <= 0 || callbacks > MAX_GATE_THREADS) return NativeInvocationCompletion::kInternalError;
    g_native_storage = nullptr;
    g_success_flag = nullptr;
    aicpu_invalidate_run_terminal(region_base);
    auto *storage = reinterpret_cast<NativeInvocationResultStorage *>(region_base);
    if (storage != nullptr) cache_invalidate_range(&storage->evidence, sizeof(storage->evidence));
    if (!g_native_completion.begin(callbacks, storage != nullptr ? &storage->evidence : nullptr))
        return NativeInvocationCompletion::kInternalError;
    g_native_storage = storage;
    if (storage != nullptr) cache_flush_range(&storage->evidence, sizeof(storage->evidence));
    return 0;
}

extern "C" bool aicpu_accept_runtime_terminal(RunTerminalSelection selection, const void *payload, size_t bytes) {
    return g_native_completion.accept_runtime_terminal(selection, payload, bytes);
}

extern "C" void aicpu_wait_for_native_invocation_callbacks() { g_native_completion.wait_for_callbacks(); }
extern "C" const uint32_t *aicpu_peer_cancel_flag() {
    return g_native_storage ? &g_native_storage->peer_cancel_requested : nullptr;
}

extern "C" void aicpu_arm_success_flag(uint32_t *target) {
    __atomic_store_n(target, 0u, __ATOMIC_RELAXED);
    cache_flush_range(target, sizeof(*target));
    g_success_flag = target;
}

extern "C" int32_t aicpu_finish_native_invocation(int32_t callback_index, int32_t status, void (*finish_dfx)(int32_t)) {
    return g_native_completion.finish(
        callback_index, status,
        [](RunTerminalSelection result, const void *payload, size_t bytes) {
            const uint64_t base = reinterpret_cast<uint64_t>(g_native_storage);
            if (base != 0 &&
                !aicpu_publish_run_terminal(base, result.verdict, result.code, result.source, payload, bytes))
                return NativeTerminalPublication::InvalidState;
            if (g_success_flag != nullptr && result.verdict == DeviceRunVerdict::Ok) {
                __atomic_store_n(g_success_flag, 1u, __ATOMIC_RELEASE);
                cache_flush_range(g_success_flag, sizeof(*g_success_flag));
            }
            return base == 0 ? NativeTerminalPublication::NotRequested : NativeTerminalPublication::Published;
        },
        [finish_dfx](int32_t final_status) {
            if (g_native_storage != nullptr)
                cache_flush_range(&g_native_storage->evidence, sizeof(g_native_storage->evidence));
            if (finish_dfx != nullptr) finish_dfx(final_status);
        }
    );
}
