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
inline constexpr uint32_t kCqeEntryIdxMask = 0xFFFFu;
inline constexpr uint32_t kDoorbellMask = 0xFFFFFFu;

#if defined(__BYTE_ORDER__)
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "URMA CQE head decoding requires little endian");
#endif

SIMPLER_URMA_CQ_DEVICE inline bool has_reached(uint32_t current, uint32_t target) {
    return static_cast<int32_t>(current - target) >= 0;
}

// A power-of-two CQ depth selects the low bit of the lap number.
SIMPLER_URMA_CQ_DEVICE inline bool cqe_owner_pending(uint32_t status, uint32_t sequence, uint32_t depth) {
    return ((status >> 2) & 1u) == ((sequence & depth) != 0);
}

SIMPLER_URMA_CQ_DEVICE inline bool is_power_of_two(uint32_t value) { return value != 0 && (value & (value - 1u)) == 0; }

SIMPLER_URMA_CQ_DEVICE inline bool valid_row(
    uint64_t cq_buf, uint64_t cq_tail, uint64_t cq_db, uint32_t cqe_shift, uint32_t cq_depth, uint64_t sq_tail,
    uint32_t sq_depth
) {
    return cq_buf != 0 && cq_buf % sizeof(uint64_t) == 0 && cq_tail != 0 && cq_db != 0 && sq_tail != 0 &&
           cqe_shift == 6 && is_power_of_two(cq_depth) && is_power_of_two(sq_depth) && cq_depth < (1u << 31) &&
           sq_depth <= kCqeEntryIdxMask + 1u;
}

template <typename PollState, typename Reader>
SIMPLER_URMA_CQ_DEVICE inline PollState
inspect_cq_entries(const Reader &reader, uint64_t buffer, uint32_t depth, uint32_t completed, uint32_t target) {
    for (uint32_t sequence = completed; sequence != target; ++sequence) {
        const uint64_t address = buffer + kCqeBytes * static_cast<uint64_t>(sequence & (depth - 1u));
        uint32_t status;
        if (!reader.read(address, status)) return PollState::FAILED;
        if (cqe_owner_pending(status, sequence, depth)) return PollState::PENDING;
        if ((status >> 16) != 0) return PollState::FAILED;
    }
    return PollState::READY;
}

SIMPLER_URMA_CQ_DEVICE inline uint32_t
completed_bb_step(uint32_t completed_bb, uint32_t cqe_entry_idx, uint32_t sq_depth) {
    // The CQE index can span SQ laps. As in PTO, use the physical SQ ring position.
    const uint32_t completed_idx = completed_bb & (sq_depth - 1u);
    return ((cqe_entry_idx - completed_idx) & (sq_depth - 1u)) + 1u;
}

struct NoRowReceipt {
    SIMPLER_URMA_CQ_DEVICE void record(uint32_t, uint32_t) const {}
};

struct NoPendingHook {
    SIMPLER_URMA_CQ_DEVICE void operator()(uint32_t, uint64_t) const {}
};

// The caller serializes row consumers. A receipt records the verified prefix before any tail is published.
// A5 HBG can observe the first missing entry without retiring any part of the prefix.
template <typename PollState, typename Io, typename Receipt = NoRowReceipt, typename OnPending = NoPendingHook>
SIMPLER_URMA_CQ_DEVICE inline PollState poll_row(
    Io &io, uint64_t cq_buf, uint64_t cq_tail, uint64_t cq_db, uint32_t cqe_shift, uint32_t cq_depth, uint64_t sq_tail,
    uint32_t sq_depth, uint32_t target_bb, uint32_t target_cqe, Receipt receipt = {}, OnPending on_pending = {}
) {
    if (!valid_row(cq_buf, cq_tail, cq_db, cqe_shift, cq_depth, sq_tail, sq_depth)) return PollState::FAILED;
    const uint32_t completed_cqe = io.load_u32(cq_tail);
    const uint32_t completed_bb = io.load_u32(sq_tail);
    if (has_reached(completed_cqe, target_cqe)) {
        if (!has_reached(completed_bb, target_bb)) return PollState::FAILED;
        // The retired prefix can be older than the live ring window.
        const uint32_t retired_cqes = completed_cqe - target_cqe;
        const uint32_t retired_bbs = completed_bb - target_bb;
        const bool consistent = retired_cqes == 0 ? retired_bbs == 0 : retired_cqes <= retired_bbs;
        return consistent ? PollState::READY : PollState::FAILED;
    }
    const uint32_t cqe_delta = target_cqe - completed_cqe;
    const uint32_t bb_delta = target_bb - completed_bb;
    // Each CQE accounts for at least one SQ basic block in the same prefix.
    if (cqe_delta > cq_depth || bb_delta > sq_depth || cqe_delta > bb_delta) return PollState::FAILED;
    uint32_t settled_bb = completed_bb;
    uint64_t advanced_bbs = 0;
    for (uint32_t sequence = completed_cqe; sequence != target_cqe; ++sequence) {
        const uint64_t address = cq_buf + kCqeBytes * static_cast<uint64_t>(sequence & (cq_depth - 1u));
        const uint64_t cqe_head = io.load_u64(address);
        const uint32_t status = static_cast<uint32_t>(cqe_head);
        if (cqe_owner_pending(status, sequence, cq_depth)) {
            on_pending(sequence, address);
            return PollState::PENDING;
        }
        if ((status >> 16) != 0) return PollState::FAILED;
        const uint32_t entry_idx = static_cast<uint32_t>(cqe_head >> 32) & kCqeEntryIdxMask;

        const uint32_t step = completed_bb_step(settled_bb, entry_idx, sq_depth);
        advanced_bbs += step;
        if (advanced_bbs > bb_delta) return PollState::FAILED;
        settled_bb += step;
    }
    if (advanced_bbs != bb_delta) return PollState::FAILED;
    receipt.record(settled_bb, target_cqe);
    // The producer reads the CQ tail first and expects the SQ tail to cover that prefix.
    io.store_u32(cq_db, target_cqe & kDoorbellMask);
    io.store_u32(sq_tail, settled_bb);
    io.store_u32(cq_tail, target_cqe);
    return PollState::READY;
}

}  // namespace simpler::comm::async::urma

#undef SIMPLER_URMA_CQ_DEVICE
