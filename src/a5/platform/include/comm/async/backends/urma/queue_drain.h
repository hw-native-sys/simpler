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

#include <stddef.h>
#include <type_traits>

#include "comm/async/backends/urma/completion.h"
#include "platform_comm/urma_run_binding.h"

namespace simpler::comm::async::urma {

// Drain uses only these fields of the PTO wire records. The provider TU checks
// their sizes and offsets against the pinned PTO types.
inline constexpr uint32_t kMaxDrainRowsPerPeer = 256;

struct DrainWorkspace {
    uint32_t rows_per_peer;
    uint32_t rank_count;
    uint64_t sq;
    uint64_t unused_rq;
    uint64_t scq;
    uint64_t reserved[3];
    uint32_t layout;
    uint32_t jetty_count;
    uint32_t jetties_per_core;
    uint32_t reserved_tail[13];
};

struct DrainSq {
    uint64_t unused_buffer;
    uint64_t head;
    uint64_t tail;
    uint64_t unused_doorbell;
    uint32_t reserved_head[2];
    uint32_t depth;
    uint32_t reserved_tail[4];
    uint32_t submitted_cqes;
};

struct alignas(kCqBytes) DrainCq {
    uint64_t buffer;
    uint64_t unused_head;
    uint64_t tail;
    uint64_t doorbell;
    uint32_t unused_cqn;
    uint32_t shift;
    uint32_t depth;
    uint32_t doorbell_mode;
};

static_assert(std::is_trivially_copyable_v<DrainWorkspace> && std::is_standard_layout_v<DrainWorkspace>);
static_assert(sizeof(DrainWorkspace) == 120);
static_assert(offsetof(DrainWorkspace, rows_per_peer) == kInfoRows);
static_assert(offsetof(DrainWorkspace, rank_count) == kInfoRankCount);
static_assert(offsetof(DrainWorkspace, sq) == kInfoSq);
static_assert(offsetof(DrainWorkspace, scq) == kInfoScq);
static_assert(offsetof(DrainWorkspace, layout) == kInfoLayout);
static_assert(offsetof(DrainWorkspace, jetty_count) == kInfoJettyCount);
static_assert(offsetof(DrainWorkspace, jetties_per_core) == kInfoJettiesPerCore);
static_assert(sizeof(DrainSq) == kWqBytes);
static_assert(offsetof(DrainSq, tail) == kWqTail);
static_assert(offsetof(DrainSq, depth) == kWqDepth);
static_assert(sizeof(DrainCq) == kCqBytes);
static_assert(offsetof(DrainCq, buffer) == kCqBuf);
static_assert(offsetof(DrainCq, tail) == kCqTail);
static_assert(offsetof(DrainCq, doorbell) == kCqDb);
static_assert(offsetof(DrainCq, shift) == kCqShift);
static_assert(offsetof(DrainCq, depth) == kCqDepth);
static_assert(offsetof(DrainCq, doorbell_mode) == kCqDbMode);

namespace shutdown_detail {

struct RowOwner {
    uint64_t value;
    uint64_t verified_targets;
    uint64_t exclusive_targets;
    uint64_t exclusive_span;
};

static_assert(std::is_trivially_copyable_v<RowOwner> && std::is_standard_layout_v<RowOwner>);
static_assert(sizeof(RowOwner) == sizeof(uint64_t) * 4);
static_assert(offsetof(RowOwner, exclusive_targets) == offsetof(UrmaRowOwner, exclusive_targets));
static_assert(offsetof(RowOwner, exclusive_span) == offsetof(UrmaRowOwner, exclusive_span));
static_assert(offsetof(RowOwner, value) == offsetof(UrmaRowOwner, value));
static_assert(offsetof(RowOwner, verified_targets) == offsetof(UrmaRowOwner, verified_targets));

inline bool valid_address(uint64_t address, uint64_t bytes, uint64_t alignment) {
    return address != 0 && address % alignment == 0 && address <= UINT64_MAX - bytes;
}

inline bool contains_rows(const UrmaRunBinding &binding, uint64_t address, uint64_t entry_size, uint32_t count) {
    if (address < binding.workspace + sizeof(DrainWorkspace) || address % alignof(uint64_t) != 0) return false;
    const auto offset = address - binding.workspace;
    return offset <= binding.workspace_bytes && count <= (binding.workspace_bytes - offset) / entry_size;
}

inline bool valid_cq_writeback(const DrainSq &sq, const DrainCq &cq) {
    return cq.doorbell_mode == kDbModeSw &&
           valid_row(cq.buffer, cq.tail, cq.doorbell, cq.shift, cq.depth, sq.tail, sq.depth) &&
           valid_address(cq.doorbell, sizeof(uint32_t), alignof(uint32_t)) &&
           valid_address(cq.buffer, uint64_t{cq.depth} * kCqeBytes, alignof(uint64_t));
}

template <typename Memory>
bool publish_tails(
    const Memory &memory, const DrainSq &sq, const DrainCq &cq, uint64_t release_address, uint32_t bb, uint32_t cqe
) {
    // A software CQ doorbell publishes an absolute consumer index.
    return memory.write(cq.doorbell, cqe & kDoorbellMask) && memory.write(sq.tail, bb) && memory.write(cq.tail, cqe) &&
           memory.write(release_address, uint64_t{0});
}

template <typename Memory, typename Expired>
UrmaQueueState inspect_prefix(
    const Memory &memory, const DrainSq &sq, const DrainCq &cq, uint32_t target_bb, Expired expired,
    UrmaDrainReport &report
) {
    const uint32_t bb_count = target_bb - report.sq_tail;
    uint32_t bb = report.sq_tail;
    for (uint32_t seq = report.cq_tail; seq != sq.submitted_cqes; ++seq) {
        if (expired()) {
            report.reason = UrmaDrainReason::BUDGET;
            return UrmaQueueState::PENDING;
        }
        const uint64_t address = cq.buffer + uint64_t{seq & (cq.depth - 1)} * kCqeBytes;
        uint64_t word{};
        if (!memory.read(address, word)) {
            report.reason = UrmaDrainReason::QUEUE_READ;
            return UrmaQueueState::FAILED;
        }
        const auto status = static_cast<uint32_t>(word);
        if (((status >> 2) & 1u) == ((seq / cq.depth) & 1u)) {
            report.reason = UrmaDrainReason::CQE_PENDING;
            return UrmaQueueState::PENDING;
        }
        if ((status >> 16) != 0) {
            report.cqe_error = static_cast<int32_t>(status >> 16);
            report.reason = UrmaDrainReason::CQE_ERROR;
            return UrmaQueueState::FAILED;
        }
        bb += completed_bb_step(bb, static_cast<uint32_t>(word >> 32) & kCqeEntryIdxMask, sq.depth);
        if (bb - report.sq_tail > bb_count) break;
    }
    if (bb == target_bb) return UrmaQueueState::READY;
    report.reason = UrmaDrainReason::CQE_PREFIX;
    return UrmaQueueState::FAILED;
}

}  // namespace shutdown_detail

// Only the stopped Run's exclusive queue owner may pass Repair=true.
// Read-only validation for domain destruction uses the same layout and counters.
template <bool Repair, typename Memory, typename Expired>
UrmaQueueState scan_stopped_queues(
    const Memory &memory, const UrmaRunBinding &binding, uint32_t &row, Expired expired, UrmaDrainReport &report,
    bool exclusive_rows = false
) {
    using namespace shutdown_detail;
    using State = UrmaQueueState;
    using Reason = UrmaDrainReason;
    const auto finish = [&](State state, Reason reason) {
        report.reason = reason;
        return state;
    };
    report.row = UINT32_MAX;
    if (!valid_address(binding.workspace, binding.workspace_bytes, alignof(DrainWorkspace)) ||
        binding.workspace_bytes < sizeof(DrainWorkspace) || binding.local_rank >= binding.rank_count ||
        binding.jetties_per_core == 0 || binding.jetties_per_core > kMaxJettiesPerCore ||
        binding.rows_per_peer % binding.jetties_per_core != 0 || (Repair && binding.row_owner == 0))
        return finish(State::FAILED, Reason::BINDING);
    DrainWorkspace info{};
    if (!memory.read(binding.workspace, info)) return finish(State::FAILED, Reason::WORKSPACE);
    if (info.layout != kLayoutPerPeer || info.rank_count != binding.rank_count || info.rows_per_peer == 0 ||
        info.rows_per_peer > kMaxDrainRowsPerPeer || info.jetties_per_core != binding.jetties_per_core ||
        uint64_t{info.rank_count} * info.rows_per_peer != info.jetty_count ||
        !contains_rows(binding, info.sq, sizeof(DrainSq), info.jetty_count) ||
        !contains_rows(binding, info.scq, sizeof(DrainCq), info.jetty_count))
        return finish(State::FAILED, Reason::QUEUE_METADATA);
    if (binding.row_owner != 0 &&
        (info.rows_per_peer != binding.rows_per_peer ||
         !valid_address(binding.row_owner, uint64_t{info.jetty_count} * sizeof(UrmaRowOwner), alignof(UrmaRowOwner))))
        return finish(State::FAILED, Reason::OWNER);

    for (; row < info.jetty_count; ++row) {
        if (row / info.rows_per_peer == binding.local_rank) continue;
        report.row = row;
        report.owner = 0;
        report.sq_head = report.sq_tail = report.cq_tail = 0;
        report.sq_depth = report.cq_depth = 0;
        report.cqe_error = 0;
        if (expired()) return finish(State::PENDING, Reason::BUDGET);
        DrainSq sq{};
        DrainCq cq{};
        if (!memory.read(info.sq + uint64_t{row} * sizeof(sq), sq) ||
            !memory.read(info.scq + uint64_t{row} * sizeof(cq), cq))
            return finish(State::FAILED, Reason::QUEUE_READ);
        report.sq_depth = sq.depth;
        report.cq_depth = cq.depth;
        if (!valid_address(sq.head, sizeof(uint32_t), alignof(uint32_t)) ||
            !valid_address(sq.tail, sizeof(uint32_t), alignof(uint32_t)) ||
            !valid_address(cq.tail, sizeof(uint32_t), alignof(uint32_t)))
            return finish(State::FAILED, Reason::QUEUE_METADATA);
        if (!memory.read(sq.head, report.sq_head) || !memory.read(sq.tail, report.sq_tail) ||
            !memory.read(cq.tail, report.cq_tail))
            return finish(State::FAILED, Reason::QUEUE_READ);

        const auto owner_address = binding.row_owner + uint64_t{row} * sizeof(UrmaRowOwner);
        RowOwner owner{};
        if (binding.row_owner != 0 && !memory.read(owner_address, owner)) return finish(State::FAILED, Reason::OWNER);
        report.owner = owner.value;
        const uint32_t open_bb = report.sq_head - report.sq_tail;
        const uint32_t open_cqes = sq.submitted_cqes - report.cq_tail;
        if constexpr (!Repair) {
            if (open_bb != 0 || open_cqes != 0 || owner.value != 0 || owner.exclusive_span != 0)
                return finish(State::PENDING, Reason::QUEUE_COUNTERS);
        } else {
            if (owner.exclusive_span != 0) {
                const auto target_bb = static_cast<uint32_t>(owner.exclusive_targets);
                const auto target_cqe = static_cast<uint32_t>(owner.exclusive_targets >> 32);
                const uint32_t remaining_bb = target_bb - report.sq_tail;
                const uint32_t remaining_cqes = target_cqe - report.cq_tail;
                const uint32_t later_bb = report.sq_head - target_bb;
                const uint32_t later_cqes = sq.submitted_cqes - target_cqe;
                if (!exclusive_rows || owner.value != 0 || !valid_cq_writeback(sq, cq) ||
                    owner.exclusive_span > sq.depth || (remaining_bb != 0 && remaining_bb != owner.exclusive_span) ||
                    remaining_cqes > 1 || later_cqes >= cq.depth)
                    return finish(State::FAILED, Reason::OWNER);
                if (later_bb > sq.depth || open_bb > sq.depth ||
                    (later_cqes == 0 ? later_bb != 0 : later_cqes > later_bb))
                    return finish(State::FAILED, Reason::QUEUE_COUNTERS);
                // The armed CQE must still occupy its slot and end exactly at the saved BB.
                // A producer can append work without consuming the queue.
                auto armed = sq;
                armed.submitted_cqes = target_cqe;
                auto prefix = report;
                prefix.sq_tail = target_bb - static_cast<uint32_t>(owner.exclusive_span);
                prefix.cq_tail = target_cqe - 1;
                auto checked = inspect_prefix(memory, armed, cq, target_bb, expired, prefix);
                if (checked == State::PENDING && prefix.reason == Reason::CQE_PENDING &&
                    (!remaining_bb || !remaining_cqes))
                    return finish(State::FAILED, Reason::QUEUE_COUNTERS);
                if (checked == State::READY && later_cqes != 0) {
                    prefix.sq_tail = target_bb;
                    prefix.cq_tail = target_cqe;
                    checked = inspect_prefix(memory, sq, cq, report.sq_head, expired, prefix);
                }
                if (checked != State::READY) {
                    report.cqe_error = prefix.cqe_error;
                    return finish(checked, prefix.reason);
                }
                if (!publish_tails(
                        memory, sq, cq, owner_address + offsetof(UrmaRowOwner, exclusive_span), report.sq_head,
                        sq.submitted_cqes
                    ))
                    return finish(State::FAILED, Reason::PUBLISH);
                continue;
            }
            if (owner.value == UrmaRowOwner::publishing) {
                const auto target_bb = static_cast<uint32_t>(owner.verified_targets);
                const auto target_cqe = static_cast<uint32_t>(owner.verified_targets >> 32);
                const uint32_t remaining_bb = target_bb - report.sq_tail;
                const uint32_t remaining_cqes = target_cqe - report.cq_tail;
                if (!valid_cq_writeback(sq, cq) || open_bb > sq.depth || open_cqes > cq.depth ||
                    remaining_bb > open_bb || remaining_cqes > open_cqes ||
                    (remaining_bb != 0 && (remaining_cqes == 0 || remaining_cqes > remaining_bb)))
                    return finish(State::FAILED, Reason::OWNER);
                // The SQ tail can already be visible while the CQ tail still awaits publication.
                const bool published = remaining_bb == 0 && remaining_cqes == 0 ?
                                           memory.write(owner_address, uint64_t{0}) :
                                           publish_tails(memory, sq, cq, owner_address, target_bb, target_cqe);
                if (!published) return finish(State::FAILED, Reason::PUBLISH);
                report.sq_tail = target_bb;
                report.cq_tail = target_cqe;
                report.owner = 0;
            } else if (owner.value != 0 && owner.value != UrmaRowOwner::inspecting) {
                return finish(State::FAILED, Reason::OWNER);
            }

            const uint32_t bb_count = report.sq_head - report.sq_tail;
            const uint32_t cqe_count = sq.submitted_cqes - report.cq_tail;
            if (bb_count == 0 && cqe_count == 0) {
                if (report.owner == UrmaRowOwner::inspecting && !memory.write(owner_address, uint64_t{0}))
                    return finish(State::FAILED, Reason::PUBLISH);
                continue;
            }
            if (!valid_cq_writeback(sq, cq) || bb_count > sq.depth || cqe_count == 0 || cqe_count > cq.depth ||
                cqe_count > bb_count)
                return finish(State::FAILED, Reason::QUEUE_COUNTERS);
            const auto checked = inspect_prefix(memory, sq, cq, report.sq_head, expired, report);
            if (checked != State::READY) return checked;
            const auto targets = (uint64_t{sq.submitted_cqes} << 32) | report.sq_head;
            if (!memory.write(owner_address + offsetof(UrmaRowOwner, verified_targets), targets) ||
                !memory.write(owner_address, UrmaRowOwner::publishing) ||
                !publish_tails(memory, sq, cq, owner_address, report.sq_head, sq.submitted_cqes))
                return finish(State::FAILED, Reason::PUBLISH);
        }
    }
    return finish(State::READY, Reason::NONE);
}

template <typename Memory>
bool stopped_queues_empty(const Memory &memory, const UrmaRunBinding &binding) {
    uint32_t row = 0;
    UrmaDrainReport report{};
    return scan_stopped_queues<false>(
               memory, binding, row,
               [] {
                   return false;
               },
               report
           ) == UrmaQueueState::READY;
}

}  // namespace simpler::comm::async::urma
