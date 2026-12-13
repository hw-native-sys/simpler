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

#include "orchestration_api.h"

extern "C" __attribute__((visibility("default"))) OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return OrchestrationConfig{.expected_arg_count = 3};
}

extern "C" __attribute__((visibility("default"))) void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const auto kind = args.scalar<int64_t>(0);
    const bool vector = kind == 1;
    const bool mixed = kind > 1;
    const int64_t skew = args.scalar<int64_t>(1);
    // Disjoint output views. The fixed prefix delays block 0 in the skew case.
    for (unsigned t = 0; t <= 8; ++t) {
        const uint32_t dims[] = {(mixed ? 3U : 1U) * 64 * 16};
        const uint32_t offset[] = {t * dims[0]};
        auto out = args.tensor(0).ref().view(dims, offset);
        CoreTaskArgs work;
        work.add_inout(out);
        work.add_scalar(int64_t(t));
        work.add_scalar(skew);
        const int64_t mask = mixed ? (t ? kind : 7) : 0;
        work.add_scalar(mask);
        work.launch_spec.set_block_num(t ? 4 : (vector ? rt_available_aiv_count() : rt_available_cluster_count()));
        work.launch_spec.set_require_sync_start(mixed || t != 0);
        if (mixed) {
            MixedKernels kernels;
            kernels.aic_kernel_id = (mask & 1) ? 0 : INVALID_KERNEL_ID;
            kernels.aiv0_kernel_id = (mask & 2) ? 1 : INVALID_KERNEL_ID;
            kernels.aiv1_kernel_id = (mask & 4) ? 1 : INVALID_KERNEL_ID;
            rt_submit_task(kernels, work);
        } else if (vector) rt_submit_aiv_task(1, work);
        else rt_submit_aic_task(0, work);
    }
}
