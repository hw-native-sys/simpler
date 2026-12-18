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
 * The CANN backing of the kernel-mode context vocabulary.
 *
 * Every platform constant the context lifecycle needs — chiefly the event
 * creation flag — is resolved here, so KernelExecutionState stays free of
 * CANN. The constant does not cross the table, so a host-only test observes
 * the lifecycle calls rather than the platform's choice of flag.
 */

#pragma once

#include <cstddef>

#include "host/kernel_execution_state.h"

/**
 * The context-lifetime operation table backed by CANN.
 *
 * Every entry is a free CANN call, so the table carries no receiver and its
 * `context` stays null. Events are created with ACL_EVENT_SYNC: the launch
 * sequence waits on them from a stream and never queries their status from
 * the host.
 */
KernelContextOps make_onboard_kernel_context_ops();

// Use the registration stream for the pinned snapshot upload or, with a null
// source, the cold worker reset. Once pending, only retry the drain on this
// stream. Neither allocation may be reused or freed before it succeeds.
int initialize_private_storage(
    void *stream, void *target, const void *source, size_t bytes, int timeout_ms, bool &pending
);
