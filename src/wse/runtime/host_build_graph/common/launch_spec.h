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
#include <utility>
#include <vector>
#include "wse/group_types.h"
#include "wse/counter_types.h"
#include <string>
#include "host_build_graph/host/orch_ops.h"

struct WseBlockPlacement {
    WseBlockPlacement(uint32_t core, std::vector<uint32_t> pes = {}) :
        core_id(core),
        thread_pes(std::move(pes)) {}

    uint32_t core_id;
    // An empty PE list uses local PEs [0, launch.thread_num).
    std::vector<uint32_t> thread_pes;
};

struct WseCounterSpec {
    uint64_t initial_value{0};
    std::vector<uint32_t> device_ids;
    uint32_t wait_timeout_ms{15000};
};
struct WseCounterDefinition {
    std::string key;
    WseCounterSpec spec;
};
// Argument references are borrowed for submit only; the runtime captures an owned copy.
struct WseLaunchSpec {
    uint32_t thread_num{1};
    // Exactly one entry per Block, indexed by block_id.
    std::vector<WseBlockPlacement> placement;
    std::vector<const CoreTaskArgs *> block_args;
    std::vector<uint32_t> group_ids;
    std::vector<wse::CounterHandle> counters;
};

struct WseOrchOps : OrchOps {
    uint32_t device_id;
    void *launch_state;
    wse::CounterHandle (*alloc_counter)(OrchContext *, const std::string &, const WseCounterSpec &);
    void (*define_group)(OrchContext *, uint32_t, const std::vector<wse::GroupMember> &);
    TaskOutputTensors (*submit_wse)(OrchContext *, int32_t, const CoreTaskArgs &, const WseLaunchSpec &);
    simpler::hbg::Tensor (*global_tensor)(OrchContext *, uint32_t, uint64_t, const uint32_t *, uint32_t, DataType);
};
