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

#include <algorithm>
#include <gtest/gtest.h>

#include "aicpu/worker_chip_orch_endpoint.h"
#include "runtime_status.h"
#include "shared_memory.h"
#include "tensormap_and_ringbuffer/cancelled_run_result.h"

namespace terminal_snapshot {

constexpr uint64_t kProviderId = 0x123456789abcdef0ULL;
constexpr uint32_t kKind = static_cast<uint32_t>(WorkerChipEndpointErrorKind::OUT_OF_BOUNDS);
constexpr uint32_t kOperation = static_cast<uint32_t>(WorkerChipEndpointOp::PAYLOAD_READ);

struct Case {
    int code;
    bool application_first;
    int scheduler;
    bool drain;
    bool complete;

    void prepare_identity() const {
        endpoint_failure_identity_reset();
        if (scheduler != 0) endpoint_failure_identity_report(kProviderId, kKind, kOperation);
    }

    void check_payload(const void *payload, size_t bytes) const {
        ASSERT_NE(payload, nullptr);
        if (!drain) {
            ASSERT_EQ(bytes, SHARED_MEMORY_ERROR_TAIL_BYTES);
            SharedMemoryHeader host{};
            std::copy_n(
                static_cast<const uint8_t *>(payload), bytes,
                reinterpret_cast<uint8_t *>(&host) + SHARED_MEMORY_ERROR_TAIL_OFFSET
            );
            EXPECT_TRUE(host.is_application_error(host.orch_error_code.load()));
            return;
        }
        using Cancelled = TmrCancelledRunResult<SHARED_MEMORY_ERROR_TAIL_BYTES>;
        using WithEndpoint = TmrCancelledRunResult<SHARED_MEMORY_ERROR_TAIL_BYTES, TmrEndpointCleanup>;
        const bool has_identity = scheduler != 0;
        ASSERT_EQ(bytes, has_identity ? sizeof(WithEndpoint) : sizeof(Cancelled));
        KernelErrorCleanup cleanup{};
        EndpointFailureIdentity identity{};
        ASSERT_TRUE(tmr_read_cancelled_result<SHARED_MEMORY_ERROR_TAIL_BYTES>(payload, bytes, cleanup, identity));
        EXPECT_EQ(cleanup.drained_conditions, 1u);
        EXPECT_EQ(cleanup.complete, complete ? 1u : 0u);
        EXPECT_EQ(cleanup.async_error, complete ? 0 : SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
        EXPECT_EQ(endpoint_failure_identity_trusted(identity), has_identity);
        if (has_identity) {
            EXPECT_EQ(identity.provider_resource_id, kProviderId);
            EXPECT_EQ(identity.kind, kKind);
            EXPECT_EQ(identity.op, kOperation);
        }
    }
};

constexpr Case kCases[] = {
    {SIMPLER_SHORT_ASYNC_COMPLETION_INVALID, false, 0, true, false},
    {SIMPLER_SHORT_ASYNC_WAIT_OVERFLOW, false, 0, true, false},
    {SIMPLER_SHORT_KERNEL_INVALID_OUTPUT, false, 0, true, true},
    {SIMPLER_SHORT_KERNEL_INDEX_OUT_OF_RANGE, false, 0, true, true},
    {SIMPLER_SHORT_KERNEL_NON_FINITE_VALUE, false, 0, true, true},
    {SIMPLER_SHORT_PEER_RUN_FAILED, false, 0, true, true},
    {SIMPLER_ERROR_ASYNC_COMPLETION_INVALID, false, 0, true, false},
    {SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW, false, 0, true, false},
    {SIMPLER_SHORT_ASYNC_COMPLETION_INVALID, true, 0, false, false},
    {SIMPLER_ERROR_ASYNC_COMPLETION_INVALID, true, 0, false, false},
    {SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW, true, 0, false, false},
    {SIMPLER_ERROR_KERNEL_INDEX_OUT_OF_RANGE, true, 0, false, false},
    {SIMPLER_ERROR_PEER_RUN_FAILED, true, 0, false, false},
    {SIMPLER_ERROR_ASYNC_COMPLETION_INVALID, true, SIMPLER_ERROR_KERNEL_INDEX_OUT_OF_RANGE, true, true},
    {SIMPLER_ERROR_ASYNC_COMPLETION_INVALID, true, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID, true, false},
};

}  // namespace terminal_snapshot
