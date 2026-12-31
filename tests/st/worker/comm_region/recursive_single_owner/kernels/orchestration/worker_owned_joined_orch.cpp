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

#include <stdint.h>

#include "aicpu/worker_chip_orch_endpoint.h"
#include "orchestration_api.h"  // NOLINT(build/include_subdir)

extern "C" {

__attribute__((visibility("default"))) OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    // Two tensors, one slot token and one fixed-width descriptor (all zero for unrelated work).
    return OrchestrationConfig{.expected_arg_count = 3 + WORKER_CHIP_ORCH_REGION_DESC_SCALAR_COUNT};
}

__attribute__((visibility("default"))) void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const uint64_t token = args.scalar(0);
    if (token != 0) {
        uint64_t desc[WORKER_CHIP_ORCH_REGION_DESC_SCALAR_COUNT];
        for (uint32_t i = 0; i < WORKER_CHIP_ORCH_REGION_DESC_SCALAR_COUNT; ++i) {
            desc[i] = args.scalar(i + 1);
        }
        WorkerChipOrchEndpoint endpoint(desc, WORKER_CHIP_ORCH_REGION_DESC_SCALAR_COUNT);
        // Each dispatch owns one cache line. The host checks both writes after the fences.
        uint64_t address = 0;
        if (!endpoint.counter_addr((token - 1) * 64, address) ||
            !endpoint.signal_notify(address, static_cast<int32_t>(token), WorkerChipOrchNotifyOp::Set)) {
            rt_report_fatal(SIMPLER_ERROR_EXPLICIT_ORCH_FATAL, "slot counter write failed");
            return;
        }
    }
    CoreTaskArgs transform;
    transform.add_input(args.tensor(0).ref());
    transform.add_output(args.tensor(1).ref());
    transform.add_scalar(7.0f);
    rt_submit_aiv_task(0, transform);
}

}  // extern "C"
