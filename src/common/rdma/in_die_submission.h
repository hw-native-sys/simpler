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
#include <pto/comm/async/rdma/backends/in_die/in_die_types.hpp>
#include "task_interface/data_type.h"

namespace simpler::rdma {

enum class InDieSubmitState { Submitted, NotSubmitted, Failed };

struct InDieSubmitResult {
    InDieSubmitState state;
    uint32_t target;
};

// Device owns only the producer lock, WQE staging, SQ head and submission doorbell.
template <typename Queue, typename Device>
PTO_DEVICE_FUNC inline InDieSubmitResult try_submit_in_die(Queue &queue, Device &device) {
    if (!device.lock()) return {InDieSubmitState::NotSubmitted, 0};
    const uint32_t head = device.read32(queue.sq.head);
    const uint32_t tail = device.read32(queue.cq.tail);
    const uint32_t sq_tail = device.read32(queue.sq.tail);
    const uint32_t depth = queue.sq.depth < queue.cq.depth ? queue.sq.depth : queue.cq.depth;
    InDieSubmitResult result{InDieSubmitState::Failed, 0};
    if (queue.sq.depth >= 2 && queue.cq.depth >= 2 && queue.sq.depth < (uint32_t{1} << 31) &&
        queue.cq.depth < (uint32_t{1} << 31) && (queue.sq.depth & (queue.sq.depth - 1)) == 0 &&
        (queue.cq.depth & (queue.cq.depth - 1)) == 0 && tail <= head && sq_tail <= head && head != UINT32_MAX &&
        device.queue_error() == 0) {
        // Both rings must have a free slot; this path never consumes a CQE.
        if (head - tail < depth - 1 && head - sq_tail < depth - 1) {
            device.stage(head);
            device.publish(head + 1);
            result = {InDieSubmitState::Submitted, head + 1};
        } else {
            result = {InDieSubmitState::NotSubmitted, 0};
        }
    }
    device.unlock();
    return result;
}

}  // namespace simpler::rdma
