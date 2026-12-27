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

#include <pto/comm/async/urma/urma_types.hpp>

#include "host_build_graph/completion_token.h"
#include "host_build_graph/completion_types.h"
#include "platform_comm/urma_run_binding.h"
#include "scheduler/gm.h"
#include "scheduler/wire_types.h"
#include "comm/async/backends/urma/cq_poll.h"

namespace simpler::percounter {

inline __aicore__ const __gm__ UrmaRunBinding *
find_urma_binding(const __gm__ PercounterControl &control, uint64_t workspace) {
    const auto &bindings = control.urma;
    const uint64_t offset = bindings.offset;
    const uint64_t bytes = control.image_bytes;
    if (workspace == 0 || bindings.count == 0 || bytes > UINTPTR_MAX - reinterpret_cast<uintptr_t>(&control) ||
        offset < sizeof(control) || offset % alignof(UrmaRunBinding) != 0 || offset > bytes ||
        bindings.count > (bytes - offset) / sizeof(UrmaRunBinding))
        return nullptr;
    const auto *domains =
        reinterpret_cast<const __gm__ UrmaRunBinding *>(reinterpret_cast<const __gm__ uint8_t *>(&control) + offset);
    for (uint32_t i = 0; i < bindings.count; ++i) {
        if (domains[i].workspace == workspace) return &domains[i];
    }
    return nullptr;
}

inline __aicore__ bool urma_binding_valid(const __gm__ UrmaRunBinding &domain) {
    using namespace pto::comm::urma;
    const uint64_t rows = uint64_t{domain.rank_count} * domain.rows_per_peer;
    return domain.workspace != 0 && domain.workspace % kCacheLineSize == 0 &&
           domain.workspace_bytes >= sizeof(UrmaInfo) && domain.workspace_bytes <= UINT64_MAX - domain.workspace &&
           domain.row_owner != 0 && domain.row_owner % alignof(UrmaRowOwner) == 0 && rows != 0 && rows <= UINT32_MAX &&
           rows <= (UINT64_MAX - domain.row_owner) / sizeof(UrmaRowOwner) && domain.local_rank < domain.rank_count &&
           domain.jetties_per_core != 0 && domain.jetties_per_core <= kUrmaMaxJettiesPerCore &&
           domain.rows_per_peer % domain.jetties_per_core == 0;
}

template <typename Queue>
inline __aicore__ bool
urma_queue_table_in_workspace(const __gm__ UrmaRunBinding &domain, uint64_t address, uint32_t count) {
    if (address < domain.workspace + sizeof(pto::comm::urma::UrmaInfo) || address % alignof(Queue) != 0) return false;
    const uint64_t offset = address - domain.workspace;
    return offset <= domain.workspace_bytes && count <= (domain.workspace_bytes - offset) / sizeof(Queue);
}

// The binding bounds must be validated before the workspace is dereferenced.
inline __aicore__ bool urma_workspace_layout_valid(const __gm__ UrmaRunBinding &domain) {
    using namespace pto::comm::urma;
    const auto *info = reinterpret_cast<const __gm__ UrmaInfo *>(domain.workspace);
    return info->layout == UrmaLayout::PER_PEER && info->rankCount == domain.rank_count &&
           info->rowsPerPeer == domain.rows_per_peer && info->jettiesPerCore == domain.jetties_per_core &&
           uint64_t{info->rowsPerPeer} * info->rankCount == info->jettyCount &&
           urma_queue_table_in_workspace<UrmaWQCtx>(domain, info->sqPtr, info->jettyCount) &&
           urma_queue_table_in_workspace<UrmaCqCtx>(domain, info->scqPtr, info->jettyCount);
}

inline __aicore__ bool urma_workspace_valid(const __gm__ UrmaRunBinding &domain) {
    return urma_binding_valid(domain) && urma_workspace_layout_valid(domain);
}

inline __aicore__ bool urma_token_row_valid(const CompletionToken &token, const __gm__ UrmaRunBinding &domain) {
    if (token.engine != COMPLETION_ENGINE_URMA || token.completion_type != COMPLETION_TYPE_URMA_EVENT_HANDLE ||
        token.backend_cookie != domain.workspace || !urma_binding_valid(domain))
        return false;
    const uint32_t peer = static_cast<uint32_t>(token.addr >> 32) / domain.rows_per_peer;
    return peer < domain.rank_count && peer != domain.local_rank;
}

inline __aicore__ bool
urma_token_valid(const CompletionToken &token, const __gm__ UrmaRunBinding &domain, uint64_t sender_plus_one) {
    if (sender_plus_one == 0 || !urma_token_row_valid(token, domain)) return false;
    const uint32_t row = static_cast<uint32_t>(token.addr >> 32);
    return (row % domain.rows_per_peer) / domain.jetties_per_core == sender_plus_one - 1;
}

// GM operations and their scalar trace binding belong to the calling translation unit.
namespace {

struct CoreCqAccess {
    static inline __aicore__ uint32_t load(uint64_t address) {
        return percounter_gm_read(*reinterpret_cast<__gm__ uint32_t *>(address));
    }

    static inline __aicore__ uint64_t load64(uint64_t address) {
        return percounter_gm_read(*reinterpret_cast<__gm__ uint64_t *>(address));
    }

    static inline __aicore__ void store_relaxed(uint64_t address, uint32_t value) {
        percounter_scalar_memory_issue(ProfilePhase::BypassStoreIssue, 1, [=]() __aicore__ {
            auto *ptr = reinterpret_cast<__gm__ uint32_t *>(address);
#if defined(__CCE_AICORE__)
            __builtin_cce_st_dev(value, ptr, 0);
#else
            __atomic_store_n(ptr, value, __ATOMIC_RELEASE);
#endif
        });
    }

    static inline __aicore__ void fence_ddr() {
        percounter_scalar_memory_issue(ProfilePhase::DsbDdr, 1, []() __aicore__ {
#if defined(__CCE_AICORE__)
            dsb(DSB_DDR);
#else
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
        });
    }

    static inline __aicore__ void store(uint64_t address, uint32_t value) {
        store_relaxed(address, value);
        fence_ddr();
    }
};

struct CoreRowReceipt {
    __gm__ UrmaRowOwner &owner;
    inline __aicore__ void record(uint32_t bb, uint32_t cqe) const {
        percounter_gm_store(owner.verified_targets, (uint64_t{cqe} << 32) | bb);
        percounter_memory_barrier();
        percounter_gm_store(owner.value, UrmaRowOwner::publishing);
        percounter_memory_barrier();
    }
};

// Only the current wait owns this view. Queue locations are fixed for the run,
// but a different record can retire the same row and reuse the observed slot.
struct UrmaPollCache {
    struct Locked {
        const __gm__ pto::comm::urma::UrmaWQCtx *sq;
        const __gm__ pto::comm::urma::UrmaCqCtx *cq;
    };
    struct Exclusive {
        uint64_t cq_db;
        uint64_t sq_tail;
    };
    union {
        Locked locked;
        Exclusive exclusive;
    };
    __gm__ UrmaRowOwner *owner;
    uint32_t target_bb;
    uint32_t target_cqe;
    uint64_t cq_tail;
    uint64_t probe_address{0};
    union {
        uint32_t probe_sequence;
        uint32_t sq_mask;
    };
    uint32_t depth;

    inline __aicore__ bool valid() const { return probe_address != 0; }

    template <typename Sample>
    inline __attribute__((always_inline)) __aicore__ CompletionPollState poll_exclusive_inline(Sample sample) const {
        const uint64_t head = CoreCqAccess::load64(probe_address);
        const uint32_t status = static_cast<uint32_t>(head);
        if (comm::async::urma::cqe_owner_pending(status, target_cqe - 1, depth)) return CompletionPollState::PENDING;
        // One CQE accounts for 1..sq_depth blocks. Its last block is unique modulo the ring.
        if ((status >> 16) != 0 || ((static_cast<uint32_t>(head >> 32) ^ (target_bb - 1)) & sq_mask) != 0)
            return CompletionPollState::FAILED;
        // ExternalPoller producers sample the CQ tail first. It commits the SQ prefix.
        CoreCqAccess::store_relaxed(exclusive.cq_db, target_cqe & comm::async::urma::kDoorbellMask);
        CoreCqAccess::store(exclusive.sq_tail, target_bb);
        CoreCqAccess::store_relaxed(cq_tail, target_cqe);
        sample();
        CoreCqAccess::fence_ddr();
        return CompletionPollState::READY;
    }

    inline __aicore__ bool needs_locked_poll() const {
        const uint32_t status = CoreCqAccess::load(probe_address);
        return !comm::async::urma::cqe_owner_pending(status, probe_sequence, depth);
    }

    // After an odd number of laps the slot can look pending again.
    inline __aicore__ bool target_reached() const {
        return comm::async::urma::has_reached(CoreCqAccess::load(cq_tail), target_cqe);
    }

    __attribute__((noinline, cold)) __aicore__ CompletionPollResult poll_locked(bool *row_busy = nullptr);
};

static_assert(sizeof(UrmaPollCache) == 56);

struct UrmaQueueRow {
    const __gm__ pto::comm::urma::UrmaWQCtx *sq;
    const __gm__ pto::comm::urma::UrmaCqCtx *cq;
    __gm__ UrmaRowOwner *owner;

    inline __aicore__ void
    save_probe(UrmaPollCache *cache, uint32_t bb, uint32_t cqe, uint32_t sequence, uint64_t address) const {
        if (cache != nullptr) *cache = {{{sq, cq}}, owner, bb, cqe, cq->tailAddr, address, {sequence}, cq->depth};
    }
};

inline __aicore__ bool resolve_urma_row(
    const CompletionToken &token, const __gm__ UrmaRunBinding &domain, uint64_t sender_plus_one, UrmaQueueRow &out
) {
    using namespace pto::comm::urma;
    if (!urma_token_valid(token, domain, sender_plus_one) || !urma_workspace_layout_valid(domain)) return false;
    const auto *info = reinterpret_cast<const __gm__ UrmaInfo *>(domain.workspace);
    const uint32_t row = static_cast<uint32_t>(token.addr >> 32);
    out.sq = reinterpret_cast<const __gm__ UrmaWQCtx *>(info->sqPtr) + row;
    out.cq = reinterpret_cast<const __gm__ UrmaCqCtx *>(info->scqPtr) + row;
    out.owner = reinterpret_cast<__gm__ UrmaRowOwner *>(domain.row_owner) + row;
    return out.cq->dbMode == UrmaDbMode::SW_DB;
}

template <typename Inspect>
inline __aicore__ CompletionPollResult inspect_urma_row(__gm__ UrmaRowOwner *owner, bool *row_busy, Inspect inspect) {
    // Different completion records can cover the same row. A busy observer yields to the calendar.
    const bool busy = percounter_gm_compare_exchange(owner->value, uint64_t{0}, UrmaRowOwner::inspecting) != 0;
    if (row_busy) *row_busy = busy;
    if (busy) return {CompletionPollState::PENDING, SIMPLER_ERROR_NONE};
    percounter_memory_barrier();
    const auto result = inspect();
    percounter_memory_barrier();
    percounter_gm_store(owner->value, uint64_t{0});
    return {
        result, result == CompletionPollState::FAILED ? SIMPLER_ERROR_ASYNC_COMPLETION_INVALID : SIMPLER_ERROR_NONE
    };
}

inline __aicore__ CompletionPollResult poll_urma_row(
    UrmaQueueRow row, uint32_t target_bb, uint32_t target_cqe, UrmaPollCache *cache, bool *row_busy = nullptr
) {
    return inspect_urma_row(row.owner, row_busy, [=]() __aicore__ {
        return simpler::urma::poll_completion_row<CoreCqAccess, CompletionPollState>(
            row.sq, row.cq, target_bb, target_cqe, CoreRowReceipt{*row.owner},
            [=](uint32_t sequence, uint64_t address) __aicore__ {
                row.save_probe(cache, target_bb, target_cqe, sequence, address);
            }
        );
    });
}

__attribute__((noinline, cold)) __aicore__ CompletionPollResult UrmaPollCache::poll_locked(bool *row_busy) {
    return poll_urma_row({locked.sq, locked.cq, owner}, target_bb, target_cqe, this, row_busy);
}

// A claim covers at most one live CQ lap. A missing slot stays pending for
// this claim so a later target cannot retire an unchecked BB boundary.
template <typename Access>
struct UrmaRowProgress {
    const Access &access;
    uint64_t sq_tail;
    uint64_t cq_tail;
    uint32_t bb;
    uint32_t cqe;
    uint64_t pending_address{0};
    uint64_t pending_head{0};
    uint64_t last_head{0};

    inline __aicore__ uint32_t load_u32(uint64_t address) const { return address == cq_tail ? cqe : bb; }
    inline __aicore__ uint64_t load_u64(uint64_t address) {
        last_head = address == pending_address ? pending_head : access.load64(address);
        return last_head;
    }
    inline __aicore__ void store_u32(uint64_t address, uint32_t value) {
        if (address == sq_tail) bb = value;
        if (address == cq_tail) cqe = value;
    }
};

template <typename Access = CoreCqAccess>
static inline __attribute__((noinline, cold)) __aicore__ CompletionPollResult poll_urma_prefix(
    const CompletionToken &first, const __gm__ PercounterControl &control, __gm__ PercounterAsyncCompletion &group,
    uint64_t targets, uint64_t &remaining, UrmaPollCache *cache, const Access &access = {}
) {
    const auto *domain = find_urma_binding(control, first.backend_cookie);
    UrmaQueueRow row;
    if (!domain || !resolve_urma_row(first, *domain, percounter_gm_read(group.urma_sender_plus_one), row) ||
        !simpler::urma::valid_completion_row(row.sq, row.cq))
        return {CompletionPollState::FAILED, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID};

    return inspect_urma_row(row.owner, nullptr, [&]() __aicore__ {
        const auto *sq = row.sq;
        const auto *cq = row.cq;
        const uint32_t start = access.load(cq->tailAddr);
        UrmaRowProgress<Access> progress{access, sq->tailAddr, cq->tailAddr, access.load(sq->tailAddr), start};
        auto result = CompletionPollState::READY;
        for (uint64_t mask = targets; mask; mask &= mask - 1) {
            const uint32_t index = static_cast<uint32_t>(__builtin_ctzll(mask));
            const auto &entry = group.entries[index];
            const auto bb = static_cast<uint32_t>(entry.addr);
            const auto cqe = entry.expected_value;
            const auto state = comm::async::urma::poll_row<CompletionPollState>(
                progress, cq->bufAddr, cq->tailAddr, cq->dbAddr, cq->cqeShiftSize, cq->depth, sq->tailAddr, sq->depth,
                bb, cqe, comm::async::urma::NoRowReceipt{}, [&](uint32_t sequence, uint64_t address) __aicore__ {
                    progress.pending_address = address;
                    progress.pending_head = progress.last_head;
                    row.save_probe(cache, bb, cqe, sequence, address);
                }
            );
            // A missing CQE does not excuse an inconsistent later target.
            if (state == CompletionPollState::READY) remaining &= ~(uint64_t{1} << index);
            else result = state;
            if (state == CompletionPollState::FAILED) break;
        }
        if (progress.cqe != start) {
            CoreRowReceipt{*row.owner}.record(progress.bb, progress.cqe);
            access.store(cq->dbAddr, progress.cqe & comm::async::urma::kDoorbellMask);
            access.store(sq->tailAddr, progress.bb);
            access.store(cq->tailAddr, progress.cqe);
        }
        return result;
    });
}

// ArmOnly leaves a nonexclusive row for normal registration. The caller
// supplies both the probe cache and the arm result for exclusive polling.
template <bool ArmOnly = false>
inline __attribute__((noinline, cold)) __aicore__ CompletionPollResult poll_urma(
    const CompletionToken &token, const __gm__ UrmaRunBinding &domain, uint64_t sender_plus_one,
    UrmaPollCache *cache = nullptr, bool *arm_exclusive = nullptr
) {
    const CompletionPollResult invalid{CompletionPollState::FAILED, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID};
    UrmaQueueRow row;
    if (!resolve_urma_row(token, domain, sender_plus_one, row)) return invalid;
    const uint32_t bb = static_cast<uint32_t>(token.addr);
    const uint32_t cqe = token.expected_value;
    if (arm_exclusive) {
        const auto *sq = row.sq;
        const auto *cq = row.cq;
        auto *owner = row.owner;
        *arm_exclusive = false;
        if (!comm::async::urma::valid_row(
                cq->bufAddr, cq->tailAddr, cq->dbAddr, cq->cqeShiftSize, cq->depth, sq->tailAddr, sq->depth
            ))
            return invalid;
        // The CQ tail commits the SQ prefix. The independent reads do not form a snapshot.
        const uint32_t tail = CoreCqAccess::load(cq->tailAddr);
        const uint32_t sq_tail = CoreCqAccess::load(sq->tailAddr);
        const uint64_t row_owner = percounter_gm_read(owner->value);
        const uint32_t span = bb - sq_tail;
        // The sealed token carries the producer's CQE sequence. submittedWqeCount
        // can still be in the issuing AIV's cache. Every later post advances the
        // published SQ head by at least one BB within the live ring.
        if (cqe - tail == 1 && span != 0 && span <= sq->depth && row_owner == 0 &&
            CoreCqAccess::load(sq->headAddr) == bb) {
            // This is an intent, not proof of a ready CQE. Shutdown must recheck the entry.
            percounter_gm_store(owner->exclusive_targets, (uint64_t{cqe} << 32) | bb);
            percounter_memory_barrier();
            percounter_gm_store(owner->exclusive_span, uint64_t{span});
            percounter_memory_barrier();
            cache->exclusive = {cq->dbAddr, sq->tailAddr};
            cache->owner = owner;
            cache->target_bb = bb;
            cache->target_cqe = cqe;
            cache->cq_tail = cq->tailAddr;
            cache->probe_address = cq->bufAddr + uint64_t{tail & (cq->depth - 1)} * comm::async::urma::kCqeBytes;
            cache->sq_mask = sq->depth - 1;
            cache->depth = cq->depth;
            *arm_exclusive = true;
            return {CompletionPollState::PENDING, SIMPLER_ERROR_NONE};
        }
    }
    if constexpr (ArmOnly) return {CompletionPollState::PENDING, SIMPLER_ERROR_NONE};
    return poll_urma_row(row, bb, cqe, cache);
}

}  // namespace
}  // namespace simpler::percounter
