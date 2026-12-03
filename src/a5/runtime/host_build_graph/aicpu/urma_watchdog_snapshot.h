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
#include <cstring>

#include "scheduler/urma_watchdog_payload.h"
#include "scheduler/wire_types.h"

#if __has_include(<pto/comm/async/urma/urma_types.hpp>)
#include <pto/comm/async/urma/urma_types.hpp>

#include "common/urma_cq.h"
#include "platform_comm/comm_context.h"
#endif

namespace simpler::percounter {

template <typename T>
inline T urma_watchdog_load(const T &value) {
    // A5 GM is coherent. Use the same acquire load as TMR's AICPU CQ reader.
    return __atomic_load_n(&value, __ATOMIC_ACQUIRE);
}

inline bool urma_watchdog_address(uint64_t address, uint64_t bytes, uint64_t alignment) {
    return address != 0 && address % alignment == 0 && address <= UINTPTR_MAX && bytes <= UINTPTR_MAX - address;
}

template <typename T>
inline const T *urma_watchdog_region(uint64_t base, uint64_t bytes, uint64_t offset, uint64_t count) {
    if (!urma_watchdog_address(base, bytes, 1) || offset > bytes || count > (bytes - offset) / sizeof(T) ||
        (base + offset) % alignof(T) != 0)
        return nullptr;
    return reinterpret_cast<const T *>(base + offset);
}

#if __has_include(<pto/comm/async/urma/urma_types.hpp>)
enum class UrmaWatchdogCq { PENDING, READY, FAILED };

struct UrmaWatchdogCqReader {
    uint32_t &status;
    uint32_t &reads;

    bool read(uint64_t address, uint32_t &value) const {
        value = status = urma_watchdog_load(*reinterpret_cast<const uint32_t *>(address));
        ++reads;
        return true;
    }
};

inline UrmaWatchdogSample
urma_watchdog_queue(const UrmaRunBinding &binding, UrmaWatchdogToken &token, bool inspect_cqe = true) {
    using namespace pto::comm::urma;
    const uint32_t row = token.row;
    const uint32_t sender = token.sender_plus_one;
    const uint32_t target_bb = token.target_bb;
    const uint32_t target_cqe = token.target_cqe;
    if (binding.rank_count == 0 || binding.rank_count > COMM_MAX_RANK_NUM || binding.local_rank >= binding.rank_count ||
        binding.rows_per_peer == 0 || binding.rows_per_peer > kUrmaMaxRowsPerPeer || binding.jetties_per_core == 0 ||
        binding.jetties_per_core > kUrmaMaxJettiesPerCore || binding.rows_per_peer % binding.jetties_per_core != 0 ||
        sender == 0 || sender > binding.rows_per_peer / binding.jetties_per_core)
        return UrmaWatchdogSample::BindingShape;
    const uint64_t rows = uint64_t{binding.rank_count} * binding.rows_per_peer;
    const uint32_t peer = row / binding.rows_per_peer;
    if (row >= rows || peer == binding.local_rank ||
        (row % binding.rows_per_peer) / binding.jetties_per_core != sender - 1)
        return UrmaWatchdogSample::Row;

    const auto *info = urma_watchdog_region<UrmaInfo>(binding.workspace, binding.workspace_bytes, 0, 1);
    if (info == nullptr || info->layout != UrmaLayout::PER_PEER || info->rankCount != binding.rank_count ||
        info->rowsPerPeer != binding.rows_per_peer || info->jettiesPerCore != binding.jetties_per_core ||
        info->jettyCount != rows)
        return UrmaWatchdogSample::Workspace;

    token.rank_sampled = true;
    token.local_rank = binding.local_rank;
    token.peer_rank = peer;
    // The domain lease retains a separate Host-allocated owner array for the validated queue geometry.
    const uint64_t owner_bytes = rows * sizeof(UrmaRowOwner);
    if (urma_watchdog_address(binding.row_owner, owner_bytes, alignof(UrmaRowOwner)) &&
        (binding.row_owner >= binding.workspace + binding.workspace_bytes ||
         binding.row_owner + owner_bytes <= binding.workspace)) {
        const auto &owner = reinterpret_cast<const UrmaRowOwner *>(binding.row_owner)[row];
        token.row_owner = urma_watchdog_load(owner.value);
        token.receipt = urma_watchdog_load(owner.verified_targets);
        token.row_owner_sampled = true;
    }

    // Both tables must belong to the retained workspace, not just have plausible addresses.
    if (info->sqPtr < binding.workspace + sizeof(*info) || info->scqPtr < binding.workspace + sizeof(*info))
        return UrmaWatchdogSample::QueueTable;
    const auto *sqs = urma_watchdog_region<UrmaWQCtx>(
        binding.workspace, binding.workspace_bytes, info->sqPtr - binding.workspace, rows
    );
    const auto *cqs = urma_watchdog_region<UrmaCqCtx>(
        binding.workspace, binding.workspace_bytes, info->scqPtr - binding.workspace, rows
    );
    if (sqs == nullptr || cqs == nullptr ||
        (info->sqPtr <= info->scqPtr ? info->scqPtr - info->sqPtr < rows * sizeof(*sqs) :
                                       info->sqPtr - info->scqPtr < rows * sizeof(*cqs)))
        return UrmaWatchdogSample::QueueTable;
    const auto &sq = sqs[row];
    const auto &cq = cqs[row];
    if (!urma::valid_completion_row(&sq, &cq) ||
        !urma_watchdog_address(sq.headAddr, sizeof(uint32_t), alignof(uint32_t)) ||
        !urma_watchdog_address(sq.tailAddr, sizeof(uint32_t), alignof(uint32_t)) ||
        !urma_watchdog_address(cq.tailAddr, sizeof(uint32_t), alignof(uint32_t)) ||
        !urma_watchdog_address(cq.bufAddr, uint64_t{cq.depth} * 64, 64))
        return UrmaWatchdogSample::QueueShape;

    // Only the driver-owned memory fields used by submission/drain are sampled.
    // The CQ head and both doorbells are deliberately not read.
    token.sq_head = urma_watchdog_load(*reinterpret_cast<const uint32_t *>(sq.headAddr));
    token.sq_tail = urma_watchdog_load(*reinterpret_cast<const uint32_t *>(sq.tailAddr));
    token.submitted_cqe = urma_watchdog_load(sq.submittedWqeCount);
    token.cq_tail = urma_watchdog_load(*reinterpret_cast<const uint32_t *>(cq.tailAddr));
    token.sq_depth = sq.depth;
    token.cq_depth = cq.depth;
    token.queue_sampled = true;
    if (!inspect_cqe) return UrmaWatchdogSample::MetadataUnavailable;
    if (comm::async::urma::has_reached(token.cq_tail, target_cqe)) return UrmaWatchdogSample::TailReached;
    const uint32_t cqe_remaining = target_cqe - token.cq_tail;
    const uint32_t open_bb = token.sq_head - token.sq_tail;
    const uint32_t open_cqe = token.submitted_cqe - token.cq_tail;
    if (open_bb > sq.depth || open_cqe > cq.depth || cqe_remaining > open_cqe || target_bb - token.sq_tail > open_bb)
        return UrmaWatchdogSample::TargetOutsideWindow;
    constexpr uint32_t limit = 16;
    const uint32_t inspect = cqe_remaining < limit ? cqe_remaining : limit;
    uint32_t status = 0, reads = 0;
    const auto state = urma::inspect_cq_entries<UrmaWatchdogCq>(
        UrmaWatchdogCqReader{status, reads}, cq.bufAddr, cq.depth, token.cq_tail, token.cq_tail + inspect
    );
    if (state == UrmaWatchdogCq::READY)
        return cqe_remaining == inspect ? UrmaWatchdogSample::PrefixReady : UrmaWatchdogSample::ScanCapped;
    token.first_nonready_cqe = token.cq_tail + reads - 1;
    token.first_nonready_status = status;
    return state == UrmaWatchdogCq::PENDING ? UrmaWatchdogSample::CqePending : UrmaWatchdogSample::CqeError;
}
#endif

inline UrmaWatchdogSnapshot capture_urma_watchdog_snapshot(const PercounterControl &control) {
    UrmaWatchdogSnapshot snapshot{};
    auto &header = snapshot.header;
    header.registered = urma_watchdog_load(control.async_registered);
    header.settled = urma_watchdog_load(control.async_settled);
    header.version = URMA_WATCHDOG_PAYLOAD_VERSION;
    header.flags = URMA_WATCHDOG_SAMPLED;
    const uint64_t registered = header.registered;
    if (registered <= header.settled) return snapshot;

    const uint64_t base = reinterpret_cast<uintptr_t>(&control);
    const auto *groups = urma_watchdog_region<PercounterAsyncCompletion>(
        base, control.image_bytes, control.async_completions_offset, control.async_completion_capacity
    );
    if (control.async_completions_offset < sizeof(control) || groups == nullptr ||
        registered > control.async_completion_capacity) {
        header.flags |= URMA_WATCHDOG_INVALID_REGION;
        return snapshot;
    }

#if __has_include(<pto/comm/async/urma/urma_types.hpp>)
    const auto *bindings =
        control.urma.offset < sizeof(control) ?
            nullptr :
            urma_watchdog_region<UrmaRunBinding>(base, control.image_bytes, control.urma.offset, control.urma.count);
    constexpr uint32_t max_bindings = 64;
#endif
    constexpr uint32_t record_limit = 64;
    header.record_limit = registered < record_limit ? static_cast<uint32_t>(registered) : record_limit;
    // Walk from both ends so a single old blocked record is not lost behind recent settlements.
    for (uint64_t n = 0; n < header.record_limit && header.token_count < URMA_WATCHDOG_MAX_TOKENS; ++n) {
        const uint64_t i = n % 2 == 0 ? n / 2 : registered - 1 - n / 2;
        const auto &group = groups[i];
        const uint64_t mask = urma_watchdog_load(group.pending_mask);
        const uint64_t owner = urma_watchdog_load(group.calendar_defer_owner);
        if (mask == 0 || owner == UINT64_MAX || urma_watchdog_load(group.completion_add_cmd) == 0) continue;

        const uint32_t sender = urma_watchdog_load(group.urma_sender_plus_one);
        // URMA records carry a source AIV. Give pure counter/SDMA records only the count above.
        if (sender == 0) continue;
        for (uint64_t pending = mask; pending != 0 && header.token_count < URMA_WATCHDOG_MAX_TOKENS;
             pending &= pending - 1) {
            const uint32_t entry = static_cast<uint32_t>(__builtin_ctzll(pending));
            if (entry >= PERCOUNTER_ASYNC_CAPACITY) break;
            const auto &token = group.entries[entry];
            if (urma_watchdog_load(token.engine) != COMPLETION_ENGINE_URMA ||
                urma_watchdog_load(token.completion_type) != COMPLETION_TYPE_URMA_EVENT_HANDLE ||
                urma_watchdog_load(token._pad) != 0)
                continue;
            const uint64_t target = urma_watchdog_load(token.addr);
            UrmaWatchdogToken out{};
            out.group_ref = i + 1;
            out.group_owner = owner;
            out.pending_mask = mask;
            out.sender_plus_one = sender;
            out.entry = entry;
            out.row = static_cast<uint32_t>(target >> 32);
            out.target_bb = static_cast<uint32_t>(target);
            out.target_cqe = urma_watchdog_load(token.expected_value);
            out.sample = UrmaWatchdogSample::MetadataUnavailable;
#if __has_include(<pto/comm/async/urma/urma_types.hpp>)
            const uint64_t cookie = urma_watchdog_load(token.backend_cookie);
            out.sample = UrmaWatchdogSample::NoBinding;
            if (cookie != 0 && bindings != nullptr && control.urma.count <= max_bindings) {
                for (uint32_t b = 0; b < control.urma.count; ++b) {
                    if (bindings[b].workspace != cookie) continue;
                    out.sample = urma_watchdog_queue(bindings[b], out);
                    break;
                }
            }
#endif
            std::memcpy(snapshot.body + header.token_count++ * sizeof(out), &out, sizeof(out));
        }
    }
    return snapshot;
}

}  // namespace simpler::percounter
