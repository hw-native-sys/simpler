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

#include <gtest/gtest.h>

#include <map>

#include "orchestrator.h"
#include "shared_memory.h"

inline void check_parallel_group_fanin(OrchestratorState &orch, SharedMemoryHandle &sm) {
    orch.begin_scope();
    const uint32_t shape[] = {4};
    TensorCreateInfo info(shape, 1, DataType::FLOAT32);
    CoreTaskArgs alloc_args;
    alloc_args.add_output(info);
    const auto owner = orch.alloc_tensors(alloc_args);
    ASSERT_FALSE(owner.empty());
    const auto grouped = owner.get_ref(0).with_parallel_group(7);
    float storage[4]{};
    const auto other = simpler::tmr::make_tensor_external(storage, shape, 1);

    CoreTaskArgs first_args;
    first_args.add_inout(grouped);
    first_args.add_inout(other);
    const auto first = orch.submit_dummy_task(first_args).task_id();
    ASSERT_TRUE(first.is_valid());

    using Edges = std::map<TaskId, DepFlags>;
    auto check = [&](const CoreTaskArgs &args, const Edges &expected) {
        const auto task = orch.submit_dummy_task(args).task_id();
        ASSERT_TRUE(task.is_valid());
        const auto *payload = sm.header->rings[task.ring()].get_slot_state_by_task_id(task.local_id()).payload;
        ASSERT_EQ(payload->fanin_actual_count, expected.size());
        Edges actual;
        for (int i = 0; i < payload->fanin_actual_count; ++i) {
            const auto &edge = payload->fanin_inline_edges[i];
            actual.emplace(edge.slot_state()->task->task_id, edge.flags());
        }
        EXPECT_EQ(actual, expected);
    };

    // Both peers reach the allocator through the first writer. Its WAIT
    // can be reduced, but its lifetime must extend through each peer.
    CoreTaskArgs explicit_peer;
    explicit_peer.add_inout(grouped);
    explicit_peer.set_dependencies(&first, 1);
    check(explicit_peer, {{owner.task_id(), DEP_RETAIN}, {first, DEP_WAIT | DEP_RETAIN}});

    CoreTaskArgs input_peer;
    input_peer.add_inout(grouped);
    input_peer.add_input(other);
    check(input_peer, {{owner.task_id(), DEP_RETAIN}, {first, DEP_WAIT}});
}
