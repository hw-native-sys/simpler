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
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "common/endpoint_failure_identity.h"

// Written after every participating scheduler has stopped, before the run's
// terminal record is published. It describes device work, not RTS health.
struct KernelErrorCleanup {
    uint64_t task_token;
    int32_t core_error;
    int32_t async_error;
    uint32_t source;
    int32_t core;
    uint32_t expected_cores;
    uint32_t released_cores;
    uint32_t drained_conditions;
    uint32_t complete;
};

// A 208-byte error tail leaves 48 bytes for both records. The drain
// source (0..4), completion flag and validated endpoint enums fit in a byte.
struct TmrEndpointCleanup {
    uint64_t task_token;
    uint64_t provider_resource_id;
    int32_t core_error;
    int32_t async_error;
    int32_t core;
    uint32_t expected_cores;
    uint32_t released_cores;
    uint32_t drained_conditions;
    uint32_t magic;
    uint8_t source;
    uint8_t complete;
    uint8_t kind;
    uint8_t op;

    static TmrEndpointCleanup pack(const KernelErrorCleanup &cleanup, const EndpointFailureIdentity &identity) {
        return {
            cleanup.task_token,
            identity.provider_resource_id,
            cleanup.core_error,
            cleanup.async_error,
            cleanup.core,
            cleanup.expected_cores,
            cleanup.released_cores,
            cleanup.drained_conditions,
            identity.magic,
            static_cast<uint8_t>(cleanup.source),
            static_cast<uint8_t>(cleanup.complete),
            static_cast<uint8_t>(identity.kind),
            static_cast<uint8_t>(identity.op)
        };
    }
};

static_assert(sizeof(TmrEndpointCleanup) == 48);
static_assert(std::is_trivially_copyable_v<TmrEndpointCleanup> && std::is_standard_layout_v<TmrEndpointCleanup>);

template <size_t HeaderBytes, typename Retirement = KernelErrorCleanup>
struct TmrCancelledRunResult {
    uint8_t header[HeaderBytes];
    Retirement retirement;
};

template <size_t HeaderBytes>
bool tmr_read_cancelled_result(
    const void *snapshot, size_t bytes, KernelErrorCleanup &cleanup, EndpointFailureIdentity &identity
) {
    using Cancelled = TmrCancelledRunResult<HeaderBytes>;
    using WithEndpoint = TmrCancelledRunResult<HeaderBytes, TmrEndpointCleanup>;
    static_assert(std::is_trivially_copyable_v<WithEndpoint> && std::is_standard_layout_v<WithEndpoint>);
    if (snapshot == nullptr) return false;
    const auto *payload = static_cast<const uint8_t *>(snapshot);
    if (bytes == sizeof(Cancelled)) {
        std::copy_n(payload + offsetof(Cancelled, retirement), sizeof(cleanup), reinterpret_cast<uint8_t *>(&cleanup));
        identity = {};
        return true;
    }
    if (bytes != sizeof(WithEndpoint)) return false;
    TmrEndpointCleanup record;
    std::copy_n(payload + offsetof(WithEndpoint, retirement), sizeof(record), reinterpret_cast<uint8_t *>(&record));
    cleanup = {record.task_token,     record.core_error,     record.async_error,        record.source,  record.core,
               record.expected_cores, record.released_cores, record.drained_conditions, record.complete};
    identity = {record.magic, record.kind, record.op, 0, record.provider_resource_id};
    if (!endpoint_failure_identity_trusted(identity)) identity = {};
    return true;
}
