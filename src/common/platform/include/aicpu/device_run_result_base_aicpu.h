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
#include <cstddef>
#include "common/run_terminal_accumulator.h"

// The entry gate binds an optional NativeInvocationResultStorage for the
// lifetime of all callbacks. Its peer cancellation word is host-owned.
extern "C" int32_t aicpu_begin_native_invocation(int32_t callbacks, uint64_t region_base);
extern "C" const uint32_t *aicpu_peer_cancel_flag();
extern "C" bool aicpu_accept_runtime_terminal(RunTerminalSelection selection, const void *payload, size_t bytes);
extern "C" void aicpu_wait_for_native_invocation_callbacks();
// The runtime arms its own storage before work. Only the last successful
// callback confirms the sample.
extern "C" void aicpu_arm_success_flag(uint32_t *target);
extern "C" int32_t
aicpu_finish_native_invocation(int32_t callback_index, int32_t status, void (*finish_dfx)(int32_t) = nullptr);
