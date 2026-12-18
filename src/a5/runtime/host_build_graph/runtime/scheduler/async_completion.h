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
/**
 * Reading one deferred completion condition from a lane.
 *
 * The condition formats are not this runtime's to define: `CompletionToken`,
 * the `COMPLETION_TYPE_*` constants and the record layouts are the ABI a
 * backend writes and either runtime reads, so they are included here rather
 * than restated. The poll is kept here for the reason `gm.h` gives for the
 * accesses it holds -- a lane reaches this from every checkpoint, where the
 * sibling runtime reaches it from a scheduler lane that is already carrying
 * phase instrumentation, so what is one load for one of them is a traced
 * call for the other.
 *
 * Properties of the formats that matter to a calendar observer:
 *
 *   - COUNTER is an `int32_t` on the wire. A negative sample is below every
 *     supported threshold, so it reads as pending rather than as a large
 *     unsigned value.
 *   - An SDMA event record counts upward and is never cleared, so its test
 *     is a threshold and the read leaves it alone.
 *   - A CCU event is consumed by whoever observes it. The clear must not
 *     issue before the sample that justified it, and the line must read back
 *     clear afterwards: one that does not means a second observer holds the
 *     same event, which is malformed rather than merely pending.
 *   - URMA tokens name a physical queue row and an SQ/CQ target pair.
 *     The packed address can be zero after ring wrap. The Run binding and
 *     sender identify the row before the observer reads the CQ.
 */

#pragma once

#include <cstdint>

#include "backend/urma/urma_completion.h"
#include "scheduler/wire_types.h"
#include "host_build_graph/completion_types.h"
#include "host_build_graph/completion_token.h"
#include "comm/ccu/ccu_native_abi.h"
#include "comm/async/backends/ccu/completion.h"
#include "platform_comm/async/backends/counter/completion.h"
#include "platform_comm/async/backends/sdma/completion.h"
#include "platform_comm/async/dispatch.h"
#include "scheduler/gm.h"

/** A CCU event sample, ordered against the clear that may follow it. */
static inline __aicore__ uint64_t percounter_ccu_event_read(__gm__ uint64_t *event) {
    const auto value = percounter_gm_read(*event);
#if defined(__CCE_AICORE__)
    simpler::percounter::percounter_scalar_memory_issue(simpler::percounter::ProfilePhase::DsbDdr, 1, []() __aicore__ {
        dsb(DSB_DDR);
    });
#endif
    return value;
}

/** Consume the event, ordered against the read that confirms the clear. */
static inline __aicore__ void percounter_ccu_event_clear(__gm__ uint64_t *event) {
    simpler::percounter::percounter_scalar_memory_issue(
        simpler::percounter::ProfilePhase::BypassStoreIssue, 1, [event]() __aicore__ {
#if defined(__CCE_AICORE__)
            st_dev(UINT64_C(0), event, 0);
#else
            __atomic_store_n(event, UINT64_C(0), __ATOMIC_RELEASE);
#endif
        }
    );
#if defined(__CCE_AICORE__)
    simpler::percounter::percounter_scalar_memory_issue(simpler::percounter::ProfilePhase::DsbDdr, 1, []() __aicore__ {
        dsb(DSB_DDR);
    });
#endif
}

/** Whether a token names a condition this runtime knows how to read. */
inline __aicore__ bool percounter_completion_token_valid(
    const CompletionToken &token, const __gm__ simpler::percounter::PercounterControl *control = nullptr,
    uint32_t sender_plus_one = 0
) {
    if (token.engine == COMPLETION_ENGINE_URMA) {
        const auto *domain = control ? simpler::percounter::find_urma_binding(*control, token.backend_cookie) : nullptr;
        return domain && simpler::percounter::urma_token_valid(token, *domain, sender_plus_one);
    }
    if (token.addr == 0) return false;
    if (token.engine == COMPLETION_ENGINE_CCU && token.completion_type == COMPLETION_TYPE_CCU)
        return token.addr % alignof(uint64_t) == 0 && token.expected_value == 0 &&
               token.backend_cookie == SIMPLER_CCU_EVENT_MASK;
    if (token.engine != COMPLETION_ENGINE_SDMA) return false;
    if (token.completion_type == COMPLETION_TYPE_COUNTER)
        return token.addr % sizeof(uint32_t) == 0 && token.backend_cookie == 0 && token.expected_value <= INT32_MAX;
    if (token.completion_type == COMPLETION_TYPE_SDMA_EVENT_RECORD)
        return token.addr % sizeof(uint64_t) == 0 && token.expected_value == 0 && token.backend_cookie != 0;
    return false;
}

// Local to each translation unit so its loads keep that unit's profiling policy.
namespace {
struct PercounterIo {
    __aicore__ uint32_t load_u32(uint64_t addr) const {
        return percounter_gm_read(*reinterpret_cast<__gm__ uint32_t *>(addr));
    }
    __aicore__ uint64_t load_u64(uint64_t addr) const {
        return percounter_gm_read(*reinterpret_cast<__gm__ uint64_t *>(addr));
    }
    __aicore__ void store_u32(uint64_t addr, uint32_t value) const {
        (void)addr;
        (void)value;
    }
    __aicore__ void store_u64(uint64_t addr, uint64_t value) const {
        if (value == 0) percounter_ccu_event_clear(reinterpret_cast<__gm__ uint64_t *>(addr));
    }
    __aicore__ void acquire() const {}
    __aicore__ void release() const {}
    __aicore__ void device_barrier() const {
#if defined(__CCE_AICORE__)
        simpler::percounter::percounter_scalar_memory_issue(
            simpler::percounter::ProfilePhase::DsbDdr, 1, []() __aicore__ {
                dsb(DSB_DDR);
            }
        );
#endif
    }
};
}  // namespace

/** One sample of one condition; the caller re-reads a pending one later. */
static inline __aicore__ CompletionPollResult percounter_poll_valid_completion(const CompletionToken &token) {
    using HbgBackends = simpler::comm::async::BackendList<
        simpler::comm::async::counter::Backend, simpler::comm::async::sdma::Backend,
        simpler::comm::async::ccu::Backend>;
    PercounterIo io;
    simpler::comm::async::NoPollEnv env;
    return simpler::comm::async::poll_in(HbgBackends{}, token, io, env);
}

static inline __aicore__ CompletionPollResult percounter_poll_valid_completion(
    const CompletionToken &token, const __gm__ simpler::percounter::PercounterControl *control,
    __gm__ simpler::percounter::PercounterAsyncCompletion &group, simpler::percounter::UrmaPollCache *cache = nullptr,
    bool *arm_exclusive = nullptr
) {
    if (token.engine == COMPLETION_ENGINE_URMA) {
        const auto *domain = control ? simpler::percounter::find_urma_binding(*control, token.backend_cookie) : nullptr;
        if (!domain) return {CompletionPollState::FAILED, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID};
        return simpler::percounter::poll_urma(
            token, *domain, percounter_gm_read(group.urma_sender_plus_one), cache, arm_exclusive
        );
    }
    return percounter_poll_valid_completion(token);
}
