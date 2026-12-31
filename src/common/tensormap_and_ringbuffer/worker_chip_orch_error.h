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

#include "aicpu/worker_chip_orch_endpoint.h"
#include "orchestration_api.h"  // NOLINT(build/include_subdir)

// A5 can return the fatal code without the message. Publish the resource
// identity first so the Host can isolate a failure even without that text.
inline void report_worker_chip_endpoint_error(const WorkerChipOrchEndpoint &endpoint) {
    const WorkerChipEndpointError &err = endpoint.error();
    rt_report_endpoint_identity(err.region_id, static_cast<uint32_t>(err.kind), static_cast<uint32_t>(err.op));
    rt_report_fatal(
        SIMPLER_ERROR_EXPLICIT_ORCH_FATAL,
        "L3-L2 endpoint error op=%s kind=%u region=%llu counter_addr=%llu counter_operand=%d observed_counter=%d "
        "msg=%s",
        worker_chip_endpoint_op_to_string(err.op), static_cast<unsigned>(err.kind),
        static_cast<unsigned long long>(err.region_id), static_cast<unsigned long long>(err.counter_addr),
        err.counter_operand, err.observed_counter, err.message
    );
}
