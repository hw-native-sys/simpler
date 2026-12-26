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

#include <array>
#include <cstdint>

#include <pto/comm/async/rdma/backends/in_die/in_die_types.hpp>
#include <pto/comm/async/rdma/rdma_workspace_types.hpp>

namespace simpler::ut {

// In-memory IN_DIE queue with a real workspace layout and a software CQ doorbell.
struct InDieQueue {
    struct Workspace {
        pto::comm::rdma::RdmaInfo info{};
        pto::comm::rdma::in_die::Queue queues[2]{};
        pto::comm::rdma::RdmaMemInfo memory[3]{};
    } workspace;
    std::array<std::array<uint32_t, 8>, 64> cqe{};
    alignas(128) uint32_t tail = 0;
    alignas(128) uint32_t head = 1;
    alignas(128) uint32_t sq_tail = 0;
    uint64_t doorbell = 0;

    InDieQueue() {
        auto &info = workspace.info;
        info.magic = pto::comm::rdma::kRdmaWorkspaceMagic;
        info.version = pto::comm::rdma::kRdmaWorkspaceVersion;
        info.backend = pto::comm::RdmaBackend::IN_DIE;
        info.rankCount = 2;
        info.qpNum = 1;
        info.sqPtr = reinterpret_cast<uint64_t>(workspace.queues);
        info.scqPtr = info.sqPtr;
        info.memPtr = reinterpret_cast<uint64_t>(workspace.memory);
        for (auto &queue : workspace.queues) {
            queue.cq.buffer = reinterpret_cast<uint64_t>(cqe.data());
            queue.cq.tail = reinterpret_cast<uint64_t>(&tail);
            queue.cq.depth = 64;
            queue.cq.stride = 32;
            queue.cq.number = 17;
            queue.cq.doorbell = reinterpret_cast<uint64_t>(&doorbell);
            queue.sq.head = reinterpret_cast<uint64_t>(&head);
            queue.sq.tail = reinterpret_cast<uint64_t>(&sq_tail);
            queue.sq.depth = 64;
        }
    }
};

}  // namespace simpler::ut
