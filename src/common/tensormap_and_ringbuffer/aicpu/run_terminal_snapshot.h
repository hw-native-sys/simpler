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

#include "aicpu/device_run_result_aicpu.h"
#include "common/endpoint_failure_identity.h"
#include "shared_memory.h"
#include "tensormap_and_ringbuffer/cancelled_run_result.h"

namespace simpler::tmr {

template <typename Retirement>
inline void snapshot_cancelled_run(
    RunTerminalPublisher &publisher, RunTerminalSelection selection, const SharedMemoryHeader &header,
    const Retirement &retirement
) {
    using Snapshot = TmrCancelledRunResult<SHARED_MEMORY_ERROR_TAIL_BYTES, Retirement>;
    static_assert(sizeof(Snapshot) <= DEVICE_RUN_RESULT_PAYLOAD_BYTES);
    Snapshot snapshot;
    const auto *tail = reinterpret_cast<const uint8_t *>(&header) + SHARED_MEMORY_ERROR_TAIL_OFFSET;
    std::copy_n(tail, sizeof(snapshot.header), snapshot.header);
    snapshot.retirement = retirement;
    publisher.take(selection, &snapshot, sizeof(snapshot));
}

// The cleanup owner snapshots the error tail before a successor resets the arena.
// Cancelled runs share the remaining payload space between retirement and identity.
inline void snapshot_run_result(
    RunTerminalPublisher &publisher, RunTerminalSelection selection, const SharedMemoryHeader *header,
    const KernelErrorCleanup *cleanup = nullptr
) {
    if (selection.verdict != DeviceRunVerdict::Error || header == nullptr) {
        publisher.take(selection, nullptr, 0);
        return;
    }
    if (cleanup != nullptr) {
        EndpointFailureIdentity identity{};
        if (endpoint_failure_identity_load(&identity) && endpoint_failure_identity_trusted(identity)) {
            snapshot_cancelled_run(publisher, selection, *header, TmrEndpointCleanup::pack(*cleanup, identity));
        } else {
            snapshot_cancelled_run(publisher, selection, *header, *cleanup);
        }
        return;
    }
    uint8_t published[SHARED_MEMORY_ERROR_TAIL_BYTES + kEndpointFailureIdentityBytes];
    static_assert(sizeof(published) <= DEVICE_RUN_RESULT_PAYLOAD_BYTES);
    const auto *tail = reinterpret_cast<const uint8_t *>(header) + SHARED_MEMORY_ERROR_TAIL_OFFSET;
    const size_t bytes =
        endpoint_failure_compose_payload(published, sizeof(published), tail, SHARED_MEMORY_ERROR_TAIL_BYTES);
    publisher.take(selection, published, bytes);
}

}  // namespace simpler::tmr
