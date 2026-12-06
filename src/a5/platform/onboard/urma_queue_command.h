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

#include "../include/common/urma_cq.h"
#include "../../../common/platform_comm/urma_run_binding.h"

namespace simpler::urma {

enum class QueueAction : uint64_t { CheckPrefix, RingDoorbell };

struct QueueCommand {
    QueueAction action;
    uint64_t address, depth, completed, target, result_address, sq_depth, completed_bb, target_bb;
};
static_assert(std::is_trivially_copyable_v<QueueCommand> && std::is_standard_layout_v<QueueCommand>);
static_assert(sizeof(QueueCommand) == 9 * sizeof(uint64_t));

template <typename Memory>
#if defined(__CCE_AICORE__)
[aicore]
#endif
    inline UrmaQueueState
    execute_queue_command(const Memory &memory, const QueueCommand &command, uint32_t *cqe_error = nullptr) {
    if (cqe_error) *cqe_error = 0;
    if (command.action == QueueAction::RingDoorbell) {
        if (command.address == 0 || command.address % sizeof(uint32_t) != 0 || command.target > UINT32_MAX)
            return UrmaQueueState::FAILED;
        return memory.write(command.address, static_cast<uint32_t>(command.target)) ? UrmaQueueState::READY :
                                                                                      UrmaQueueState::FAILED;
    }
    if (command.action != QueueAction::CheckPrefix || command.address == 0 || command.address % sizeof(uint64_t) != 0 ||
        command.completed > UINT32_MAX || command.target > UINT32_MAX || command.completed_bb > UINT32_MAX ||
        command.target_bb > UINT32_MAX || command.depth == 0 || (command.depth & (command.depth - 1)) != 0 ||
        command.depth >= (uint64_t{1} << 31) || command.sq_depth == 0 ||
        (command.sq_depth & (command.sq_depth - 1)) != 0 || command.sq_depth >= (uint64_t{1} << 31) ||
        command.address > UINT64_MAX - command.depth * comm::async::urma::kCqeBytes)
        return UrmaQueueState::FAILED;

    const uint32_t cq_depth = static_cast<uint32_t>(command.depth);
    const uint32_t sq_depth = static_cast<uint32_t>(command.sq_depth);
    const uint32_t completed_cqe = static_cast<uint32_t>(command.completed);
    const uint32_t target_cqe = static_cast<uint32_t>(command.target);
    const uint32_t completed_bb = static_cast<uint32_t>(command.completed_bb);
    const uint32_t target_bb = static_cast<uint32_t>(command.target_bb);
    const uint32_t cqe_delta = target_cqe - completed_cqe;
    const uint32_t bb_delta = target_bb - completed_bb;
    if (cqe_delta == 0) return bb_delta == 0 ? UrmaQueueState::READY : UrmaQueueState::FAILED;
    if (cqe_delta > cq_depth || bb_delta > sq_depth || cqe_delta > bb_delta) return UrmaQueueState::FAILED;

    uint32_t settled_bb = completed_bb;
    uint64_t advanced_bbs = 0;
    for (uint32_t sequence = completed_cqe; sequence != target_cqe; ++sequence) {
        const uint64_t cqe_addr =
            command.address + comm::async::urma::kCqeBytes * static_cast<uint64_t>(sequence & (cq_depth - 1u));
        uint64_t cqe_head = 0;
        if (!memory.read64(cqe_addr, cqe_head)) return UrmaQueueState::FAILED;
        const uint32_t status = static_cast<uint32_t>(cqe_head);
        if (((status >> 2) & 1u) == ((sequence / cq_depth) & 1u)) return UrmaQueueState::PENDING;
        if ((status >> 16) != 0) {
            if (cqe_error) *cqe_error = status >> 16;
            return UrmaQueueState::FAILED;
        }
        const uint32_t entry_idx = static_cast<uint32_t>(cqe_head >> 32) & comm::async::urma::kCqeEntryIdxMask;
        const uint32_t step = comm::async::urma::completed_bb_step(settled_bb, entry_idx, sq_depth);
        advanced_bbs += step;
        if (advanced_bbs > bb_delta) return UrmaQueueState::FAILED;
        settled_bb += step;
    }
    if (advanced_bbs != bb_delta) return UrmaQueueState::FAILED;
    return UrmaQueueState::READY;
}

}  // namespace simpler::urma
