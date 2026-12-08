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

inline __aicore__ bool urma_workspace_valid(const __gm__ UrmaRunBinding &domain) {
    using namespace pto::comm::urma;
    if (!urma_binding_valid(domain)) return false;
    const auto *info = reinterpret_cast<const __gm__ UrmaInfo *>(domain.workspace);
    return info->layout == UrmaLayout::PER_PEER && info->rankCount == domain.rank_count &&
           info->rowsPerPeer == domain.rows_per_peer && info->jettiesPerCore == domain.jetties_per_core &&
           uint64_t{info->rowsPerPeer} * info->rankCount == info->jettyCount &&
           urma_queue_table_in_workspace<UrmaWQCtx>(domain, info->sqPtr, info->jettyCount) &&
           urma_queue_table_in_workspace<UrmaCqCtx>(domain, info->scqPtr, info->jettyCount);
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

    static inline __aicore__ void store(uint64_t address, uint32_t value) {
        auto *ptr = reinterpret_cast<__gm__ uint32_t *>(address);
#if defined(__CCE_AICORE__)
        __builtin_cce_st_dev(value, ptr, 0);
        dsb(DSB_DDR);
#else
        __atomic_store_n(ptr, value, __ATOMIC_RELEASE);
#endif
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

inline __attribute__((noinline, cold)) __aicore__ CompletionPollResult
poll_urma(const CompletionToken &token, const __gm__ UrmaRunBinding &domain, uint64_t sender_plus_one) {
    using namespace pto::comm::urma;
    const CompletionPollResult invalid{CompletionPollState::FAILED, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID};
    if (!urma_token_valid(token, domain, sender_plus_one) || !urma_workspace_valid(domain)) return invalid;
    const auto *info = reinterpret_cast<const __gm__ UrmaInfo *>(domain.workspace);
    const uint32_t row = static_cast<uint32_t>(token.addr >> 32);
    const auto *sq = reinterpret_cast<const __gm__ UrmaWQCtx *>(info->sqPtr) + row;
    const auto *cq = reinterpret_cast<const __gm__ UrmaCqCtx *>(info->scqPtr) + row;
    if (cq->dbMode != UrmaDbMode::SW_DB) return invalid;
    auto &owner = reinterpret_cast<__gm__ UrmaRowOwner *>(domain.row_owner)[row];
    // Different completion records can cover the same row. A busy observer yields to the calendar.
    if (percounter_gm_compare_exchange(owner.value, uint64_t{0}, UrmaRowOwner::inspecting) != 0)
        return {CompletionPollState::PENDING, SIMPLER_ERROR_NONE};
    percounter_memory_barrier();
    const auto result = simpler::urma::poll_completion_row<CoreCqAccess, CompletionPollState>(
        sq, cq, static_cast<uint32_t>(token.addr), token.expected_value, CoreRowReceipt{owner}
    );
    percounter_memory_barrier();
    percounter_gm_store(owner.value, uint64_t{0});
    return {
        result, result == CompletionPollState::FAILED ? SIMPLER_ERROR_ASYNC_COMPLETION_INVALID : SIMPLER_ERROR_NONE
    };
}

}  // namespace
}  // namespace simpler::percounter
