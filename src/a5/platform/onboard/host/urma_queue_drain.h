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

#include <type_traits>
#include <utility>
#include <pto/comm/async/urma/urma_types.hpp>
#include "../../include/common/urma_cq.h"
#include "platform_comm/urma_run_lease.h"

namespace simpler::urma {

namespace detail {

template <typename Memory, typename = void>
struct ControlInFlightQuery {
    static bool get(const Memory &) { return false; }
};

template <typename Memory>
struct ControlInFlightQuery<Memory, std::void_t<decltype(std::declval<const Memory &>().control_in_flight())>> {
    static bool get(const Memory &memory) { return memory.control_in_flight(); }
};

template <typename Memory, typename = void>
struct BudgetExhaustedQuery {
    static bool get(const Memory &) { return false; }
};

template <typename Memory>
struct BudgetExhaustedQuery<Memory, std::void_t<decltype(std::declval<const Memory &>().control_budget_exhausted())>> {
    static bool get(const Memory &memory) { return memory.control_budget_exhausted(); }
};

template <typename Memory>
const char *classify_pending_reason(
    const Memory &memory, UrmaScanState state, const char *failed, const char *launch_blocked, const char *in_flight,
    const char *budget_exhausted, const char *pending
) {
    if (state == UrmaScanState::FAILED) return failed;
    if (state == UrmaScanState::LAUNCH_BLOCKED) return launch_blocked;
    if (ControlInFlightQuery<Memory>::get(memory)) return in_flight;
    if (budget_exhausted != nullptr && BudgetExhaustedQuery<Memory>::get(memory)) return budget_exhausted;
    return pending;
}

}  // namespace detail

template <typename Memory>
UrmaScanState publish_urma_receipt(const Memory &memory, UrmaQueueReceipt &receipt) {
    if (!receipt.cq_published) {
        if (!memory.write(receipt.cq_tail, receipt.target_cqe)) return UrmaScanState::FAILED;
        receipt.cq_published = true;
    }
    if (!receipt.doorbell_published) {
        const auto state = memory.ring_doorbell(receipt.cq_doorbell, receipt.target_cqe & 0xffffffu);
        if (state != UrmaScanState::READY) return state;
        receipt.doorbell_published = true;
    }
    if (!memory.write(receipt.sq_tail, receipt.target_bb)) return UrmaScanState::FAILED;
    if (receipt.stopped_owner && !memory.write(receipt.stopped_owner, uint64_t{0})) return UrmaScanState::FAILED;
    receipt = {};
    return UrmaScanState::READY;
}

inline bool valid_drain_row(const pto::comm::urma::UrmaWQCtx &sq, const pto::comm::urma::UrmaCqCtx &cq) {
    return valid_completion_row(&sq, &cq) && ((cq.tailAddr | cq.dbAddr | sq.tailAddr) % sizeof(uint32_t)) == 0 &&
           cq.dbMode == pto::comm::urma::UrmaDbMode::SW_DB;
}

// Only an exclusive stopped Run can resume the Core's verified prefix or clear its abandoned inspection.
template <typename Memory>
UrmaScanState resume_stopped_owner(
    const Memory &memory, const UrmaRowOwner &owner, uint64_t address, const pto::comm::urma::UrmaWQCtx &sq,
    const pto::comm::urma::UrmaCqCtx &cq, uint32_t submitted_bb, uint32_t &completed_bb, uint32_t &completed_cqe,
    UrmaQueueReceipt *receipt
) {
    using State = UrmaScanState;
    if (!receipt) return State::PENDING;
    if (owner.value != UrmaRowOwner::publishing || !valid_drain_row(sq, cq)) return State::FAILED;
    const auto bb = static_cast<uint32_t>(owner.verified_targets);
    const auto cqe = static_cast<uint32_t>(owner.verified_targets >> 32);
    const auto open_bb = submitted_bb - completed_bb;
    const auto open_cqe = sq.submittedWqeCount - completed_cqe;
    if (open_bb > sq.depth || bb - completed_bb > open_bb || open_cqe > cq.depth || cqe - completed_cqe > open_cqe ||
        (cqe - completed_cqe) > (bb - completed_bb))
        return State::FAILED;
    if (bb == completed_bb) {
        if (cqe != completed_cqe) return State::FAILED;
        return memory.write(address, uint64_t{0}) ? State::READY : State::FAILED;
    }
    // SW_DB publishes an absolute consumer index. Replaying the same index grants no extra credit.
    *receipt = {cq.tailAddr, cq.dbAddr, sq.tailAddr, cqe, bb, cqe == completed_cqe, false, address};
    const auto state = publish_urma_receipt(memory, *receipt);
    if (state == State::READY) {
        completed_bb = bb;
        completed_cqe = cqe;
    }
    return state;
}

// Domain close observes every row. A stopped Run owns its rows until it finishes the scan.
template <typename Memory>
UrmaScanState check_urma_queues(
    const Memory &memory, const UrmaRunBinding &binding, UrmaQueueDrainProgress *progress, UrmaWait mode
) {
    using namespace pto::comm::urma;
    auto *receipt = progress ? &progress->receipt : nullptr;
    auto record_pending = [&](uint32_t row, uint32_t sq_head, uint32_t sq_tail, uint32_t submitted_cqe,
                              uint32_t cq_tail, uint32_t sq_depth, uint32_t cq_depth, uint64_t owner,
                              const char *reason) {
        if (progress != nullptr) {
            progress->pending_snapshot = {true,    0,        row,      sq_head, sq_tail, submitted_cqe,
                                          cq_tail, sq_depth, cq_depth, owner,   reason};
        }
    };
    if (receipt != nullptr && receipt->cq_tail != 0) {
        const auto state = publish_urma_receipt(memory, *receipt);
        if (state != UrmaScanState::READY) {
            const char *reason = detail::classify_pending_reason(
                memory, state, "receipt-publish-failed", "receipt-publish-launch-blocked", "receipt-publish-in-flight",
                "receipt-publish-budget-exhausted", "receipt-publish-pending"
            );
            if (progress->pending_snapshot.valid) {
                progress->pending_snapshot.row = progress->next_row;
                progress->pending_snapshot.reason = reason;
            } else {
                record_pending(progress->next_row, receipt->target_bb, 0, receipt->target_cqe, 0, 0, 0, 0, reason);
            }
            return state;
        }
    }
    if (progress != nullptr) progress->pending_snapshot = {};
    UrmaInfo info{};
    if (binding.workspace_bytes < sizeof(info) || binding.workspace > UINT64_MAX - binding.workspace_bytes ||
        binding.jetties_per_core == 0 || binding.jetties_per_core > kUrmaMaxJettiesPerCore ||
        binding.rows_per_peer % binding.jetties_per_core != 0 || !memory.read(binding.workspace, info) ||
        info.layout != UrmaLayout::PER_PEER || binding.local_rank >= binding.rank_count ||
        info.rankCount != binding.rank_count || info.rowsPerPeer == 0 || info.rowsPerPeer > kUrmaMaxRowsPerPeer ||
        info.jettiesPerCore != binding.jetties_per_core ||
        uint64_t{info.rankCount} * info.rowsPerPeer != info.jettyCount)
        return UrmaScanState::FAILED;
    // The descriptor holds the SQ/SCQ metadata. The queue buffers and doorbells may live outside it.
    const auto contains_rows = [&](uint64_t address, uint64_t entry_size) {
        if (address < binding.workspace + sizeof(info)) return false;
        const auto offset = address - binding.workspace;
        return offset <= binding.workspace_bytes && info.jettyCount <= (binding.workspace_bytes - offset) / entry_size;
    };
    if (info.sqPtr % alignof(UrmaWQCtx) != 0 || info.scqPtr % alignof(UrmaCqCtx) != 0 ||
        !contains_rows(info.sqPtr, sizeof(UrmaWQCtx)) || !contains_rows(info.scqPtr, sizeof(UrmaCqCtx)))
        return UrmaScanState::FAILED;
    const auto row_owners = binding.row_owner;
    if (row_owners && (info.rowsPerPeer != binding.rows_per_peer || row_owners % alignof(UrmaRowOwner) != 0 ||
                       row_owners > UINT64_MAX - uint64_t{info.jettyCount} * sizeof(UrmaRowOwner)))
        return UrmaScanState::FAILED;
    // One bulk copy per group keeps the empty-row check off the per-row D2H path.
    constexpr uint32_t group_size = 32;
    UrmaRowOwner owners[group_size];
    uint32_t group_begin = 0, group_end = 0;
    uint32_t observed_row = 0;
    auto &row = progress ? progress->next_row : observed_row;
    for (; row < info.jettyCount; ++row) {
        if (row / info.rowsPerPeer == binding.local_rank) continue;
        if (mode.blocking() && mode.expired()) {
            record_pending(row, 0, 0, 0, 0, 0, 0, 0, "scan-budget-exhausted");
            return UrmaScanState::PENDING;
        }
        UrmaWQCtx sq{};
        UrmaCqCtx cq{};
        uint32_t submitted_bb, completed_bb, completed_cqe;
        if (!memory.read(info.sqPtr + sizeof(sq) * row, sq) || !memory.read(info.scqPtr + sizeof(cq) * row, cq) ||
            !memory.read(sq.headAddr, submitted_bb) || !memory.read(sq.tailAddr, completed_bb) ||
            !memory.read(cq.tailAddr, completed_cqe)) {
            record_pending(row, 0, 0, 0, 0, 0, 0, 0, "queue-read-failed");
            return UrmaScanState::FAILED;
        }
        uint64_t stopped_inspector = 0;
        if (row_owners) {
            if (row >= group_end) {
                group_begin = row;
                const uint32_t left = info.jettyCount - row;
                group_end = row + (left < group_size ? left : group_size);
                if (!memory.read_owners(row_owners + sizeof(UrmaRowOwner) * row, owners, group_end - row)) {
                    record_pending(row, 0, 0, 0, 0, 0, 0, 0, "owners-read-failed");
                    return UrmaScanState::FAILED;
                }
            }
            const auto &owner = owners[row - group_begin];
            const uint64_t owner_address = row_owners + row * sizeof(UrmaRowOwner);
            if (owner.value == UrmaRowOwner::inspecting && receipt != nullptr) {
                stopped_inspector = owner_address;
            } else if (owner.value != 0) {
                const auto result = resume_stopped_owner(
                    memory, owner, owner_address, sq, cq, submitted_bb, completed_bb, completed_cqe, receipt
                );
                if (result != UrmaScanState::READY) {
                    const char *reason = detail::classify_pending_reason(
                        memory, result, "stopped-owner-failed", "stopped-owner-launch-blocked",
                        "stopped-owner-in-flight", "stopped-owner-budget-exhausted", "stopped-owner-pending"
                    );
                    record_pending(
                        row, submitted_bb, completed_bb, sq.submittedWqeCount, completed_cqe, sq.depth, cq.depth,
                        owner.value, reason
                    );
                    return result;
                }
            }
        }
        const uint32_t bb_count = submitted_bb - completed_bb;
        const uint32_t cqe_count = sq.submittedWqeCount - completed_cqe;
        if (bb_count == 0 && cqe_count == 0) {
            if (stopped_inspector && !memory.write(stopped_inspector, uint64_t{0})) {
                record_pending(row, 0, 0, 0, 0, 0, 0, UrmaRowOwner::inspecting, "owner-clear-failed");
                return UrmaScanState::FAILED;
            }
            continue;
        }
        if (receipt == nullptr || !valid_drain_row(sq, cq) || cqe_count == 0 || cqe_count > bb_count ||
            cqe_count > cq.depth || bb_count > sq.depth) {
            record_pending(
                row, submitted_bb, completed_bb, sq.submittedWqeCount, completed_cqe, sq.depth, cq.depth, 0,
                "invalid-queue"
            );
            return UrmaScanState::FAILED;
        }
        const auto checked = memory.inspect_prefix(
            cq.bufAddr, cq.depth, completed_cqe, sq.submittedWqeCount, sq.depth, completed_bb, submitted_bb
        );
        if (checked != UrmaScanState::READY) {
            const char *reason = detail::classify_pending_reason(
                memory, checked, "cqe-inspect-failed", "cqe-inspect-launch-blocked", "cqe-inspect-in-flight",
                "cqe-inspect-budget-exhausted", "cqe-not-ready"
            );
            record_pending(
                row, submitted_bb, completed_bb, sq.submittedWqeCount, completed_cqe, sq.depth, cq.depth, 0, reason
            );
            return checked;
        }
        *receipt = {cq.tailAddr,  cq.dbAddr, sq.tailAddr, sq.submittedWqeCount,
                    submitted_bb, false,     false,       stopped_inspector};
        const auto published = publish_urma_receipt(memory, *receipt);
        if (published != UrmaScanState::READY) {
            const char *reason = detail::classify_pending_reason(
                memory, published, "doorbell-failed", "doorbell-launch-blocked", "doorbell-in-flight",
                "doorbell-budget-exhausted", "doorbell-pending"
            );
            record_pending(
                row, submitted_bb, completed_bb, sq.submittedWqeCount, completed_cqe, sq.depth, cq.depth, 0, reason
            );
            return published;
        }
    }
    if (progress) {
        progress->next_row = 0;
        progress->pending_snapshot = {};
    }
    return UrmaScanState::READY;
}

}  // namespace simpler::urma
