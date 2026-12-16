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

#include "comm/async/backends/urma/cq_row.h"

#if defined(__CCE_AICORE__)
#define SIMPLER_URMA_DEVICE [aicore]
#else
#define SIMPLER_URMA_DEVICE
#endif

namespace simpler::urma {

using comm::async::urma::inspect_cq_entries;

template <typename SendQueue, typename CompletionQueue>
SIMPLER_URMA_DEVICE inline bool valid_completion_row(SendQueue wq, CompletionQueue cq) {
    return comm::async::urma::valid_row(
        cq->bufAddr, cq->tailAddr, cq->dbAddr, cq->cqeShiftSize, cq->depth, wq->tailAddr, wq->depth
    );
}

template <typename Access>
struct CqIo {
    SIMPLER_URMA_DEVICE uint32_t load_u32(uint64_t address) const { return Access::load(address); }
    SIMPLER_URMA_DEVICE uint64_t load_u64(uint64_t address) const { return Access::load64(address); }
    SIMPLER_URMA_DEVICE void store_u32(uint64_t address, uint32_t value) const { Access::store(address, value); }
};

template <
    typename Access, typename PollState, typename SendQueue, typename CompletionQueue,
    typename Receipt = comm::async::urma::NoRowReceipt, typename OnPending = comm::async::urma::NoPendingHook>
SIMPLER_URMA_DEVICE inline PollState poll_completion_row(
    SendQueue wq, CompletionQueue cq, uint32_t target_bb, uint32_t target_cqe, Receipt receipt = {},
    OnPending on_pending = {}
) {
    CqIo<Access> io;
    return comm::async::urma::poll_row<PollState>(
        io, cq->bufAddr, cq->tailAddr, cq->dbAddr, cq->cqeShiftSize, cq->depth, wq->tailAddr, wq->depth, target_bb,
        target_cqe, receipt, on_pending
    );
}

}  // namespace simpler::urma

#undef SIMPLER_URMA_DEVICE
