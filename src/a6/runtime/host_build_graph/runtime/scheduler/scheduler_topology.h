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

#include <stdint.h>

struct SchedulerClusterCoordinate {
    int32_t cluster_index;
    int32_t cluster_lane;
};

// Logical workers are C[0..N) followed by V[0..N). Sparse physical IDs
// address register windows and do not determine calendar placement.
inline __aicore__ bool scheduler_cluster_coordinate_from_worker(
    int32_t worker_id, bool is_aic, int32_t cluster_count, SchedulerClusterCoordinate *coordinate
) {
    if (coordinate == nullptr || worker_id < 0 || cluster_count <= 0) return false;
    const int32_t cluster = is_aic ? worker_id : worker_id - cluster_count;
    if (cluster < 0 || cluster >= cluster_count) return false;
    *coordinate = {cluster, is_aic ? 0 : 1};
    return true;
}
