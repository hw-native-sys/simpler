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

#if defined(__CCE_AICORE__)
#define SIMPLER_URMA_CQ_DEVICE [aicore]
#else
#define SIMPLER_URMA_CQ_DEVICE
#endif

namespace simpler::comm::async::urma {

inline constexpr uint32_t kCqeBytes = 64;
inline constexpr uint32_t kDoorbellMask = 0xFFFFFFu;

SIMPLER_URMA_CQ_DEVICE inline bool has_reached(uint32_t current, uint32_t target) {
    return static_cast<int32_t>(current - target) >= 0;
}

SIMPLER_URMA_CQ_DEVICE inline bool is_power_of_two(uint32_t value) { return value != 0 && (value & (value - 1u)) == 0; }

SIMPLER_URMA_CQ_DEVICE inline bool valid_row(
    uint64_t cq_buf, uint64_t cq_tail, uint64_t cq_db, uint32_t cqe_shift, uint32_t cq_depth, uint64_t sq_tail,
    uint32_t sq_depth
) {
    return cq_buf != 0 && cq_tail != 0 && cq_db != 0 && sq_tail != 0 && cqe_shift == 6 && is_power_of_two(cq_depth) &&
           is_power_of_two(sq_depth) && cq_depth < (1u << 31) && sq_depth < (1u << 31);
}

template <typename PollState, typename Reader>
SIMPLER_URMA_CQ_DEVICE inline PollState
inspect_cq_entries(const Reader &reader, uint64_t buffer, uint32_t depth, uint32_t completed, uint32_t target) {
    for (uint32_t sequence = completed; sequence != target; ++sequence) {
        const uint64_t address = buffer + kCqeBytes * static_cast<uint64_t>(sequence & (depth - 1u));
        uint32_t status;
        if (!reader.read(address, status)) return PollState::FAILED;
        if (((status >> 2) & 1u) == ((sequence / depth) & 1u)) return PollState::PENDING;
        if ((status >> 16) != 0) return PollState::FAILED;
    }
    return PollState::READY;
}

template <typename Io>
struct DirectCqReader {
    Io &io;
    SIMPLER_URMA_CQ_DEVICE bool read(uint64_t address, uint32_t &value) const {
        value = io.load_u32(address);
        return true;
    }
};

struct NoRowReceipt {
    SIMPLER_URMA_CQ_DEVICE void record(uint32_t, uint32_t) const {}
};

// The caller serializes row consumers. A receipt records the verified prefix before any tail is published.
template <typename PollState, typename Io, typename Receipt = NoRowReceipt>
SIMPLER_URMA_CQ_DEVICE inline PollState poll_row(
    Io &io, uint64_t cq_buf, uint64_t cq_tail, uint64_t cq_db, uint32_t cqe_shift, uint32_t cq_depth, uint64_t sq_tail,
    uint32_t sq_depth, uint32_t target_bb, uint32_t target_cqe, Receipt receipt = {}
) {
    if (!valid_row(cq_buf, cq_tail, cq_db, cqe_shift, cq_depth, sq_tail, sq_depth)) return PollState::FAILED;
    const uint32_t completed_cqe = io.load_u32(cq_tail);
    const uint32_t completed_bb = io.load_u32(sq_tail);
    if (has_reached(completed_cqe, target_cqe)) {
        return has_reached(completed_bb, target_bb) ? PollState::READY : PollState::PENDING;
    }
    if (target_cqe - completed_cqe > cq_depth || target_bb - completed_bb > sq_depth) return PollState::FAILED;
    const auto state =
        inspect_cq_entries<PollState>(DirectCqReader<Io>{io}, cq_buf, cq_depth, completed_cqe, target_cqe);
    if (state != PollState::READY) return state;
    receipt.record(target_bb, target_cqe);
    io.store_u32(cq_tail, target_cqe);
    io.store_u32(cq_db, target_cqe & kDoorbellMask);
    io.store_u32(sq_tail, target_bb);
    return PollState::READY;
}

}  // namespace simpler::comm::async::urma

#undef SIMPLER_URMA_CQ_DEVICE
