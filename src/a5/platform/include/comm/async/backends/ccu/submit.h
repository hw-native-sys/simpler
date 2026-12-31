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

#include "comm/async/backends/ccu/completion.h"
#include "comm/ccu/ccu_device_submission.h"
#include "platform_comm/async/writer.h"

#if defined(__CCE_AICORE__)
#include <pto/comm/comm_types.hpp>
#include <pto/comm/async/ccu/ccu_types.hpp>
#include <pto/comm/async_common/ccu_trigger.hpp>
#elif !defined(__gm__)
#define __gm__
#endif

namespace simpler::comm::async {
namespace ccu {

using simpler::ccu::CcuCallArg;

template <typename Buffer>
struct MissionRequest {
    const __gm__ CommContext *domain;
    uint32_t ccu_id;
    Buffer data;
    uint64_t size;
};

// A prepacked parameter buffer must remain valid until send_request_entry returns.
inline __aicore__ MissionRequest<const void *>
CcuTrigger(const __gm__ CommContext *domain, uint32_t id, const void *data, uint64_t size) {
    return {domain, id, data, size};
}

template <size_t N>
inline __aicore__ auto CcuTrigger(const __gm__ CommContext *domain, uint32_t id, const CcuCallArg (&args)[N]) {
    MissionRequest<uint64_t[N * 2]> request{domain, id, {}, 0};
    if (!simpler::ccu::resolve_call_args(domain, args, request.data, request.size)) request.domain = nullptr;
    return request;
}

inline __aicore__ bool valid(const volatile __gm__ SimplerCcuControl *mission, const void *data, uint64_t size) {
    if (!mission || mission->flags != 0 || mission->parameter_addr == 0 || mission->parameter_alignment == 0 ||
        (mission->parameter_alignment & (mission->parameter_alignment - 1)) != 0 ||
        mission->parameter_addr % mission->parameter_alignment != 0 || mission->parameter_size != size ||
        (size != 0 && !data))
        return false;
    if (mission->ready.mask != SIMPLER_CCU_EVENT_MASK || mission->trigger.mask != SIMPLER_CCU_EVENT_MASK ||
        mission->done.mask != SIMPLER_CCU_EVENT_MASK)
        return false;
    const uint64_t addresses[]{mission->ready.address, mission->trigger.address, mission->done.address};
    for (uint32_t i = 0; i < 3; ++i) {
        if (addresses[i] == 0 || addresses[i] % alignof(uint64_t) != 0) return false;
        for (uint32_t j = 0; j < i; ++j)
            if (addresses[i] == addresses[j]) return false;
    }
    return true;
}

template <typename Writer, typename Buffer>
inline __aicore__ SubmitResult submit_request(Writer &writer, const MissionRequest<Buffer> &request) {
    const auto *workspace = simpler::ccu::ccu_workspace(request.domain);
    const auto *mission = simpler::ccu::ccu_control(workspace, request.ccu_id);
    if (!valid(mission, request.data, request.size)) {
        fail(writer, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        publish(writer);
        return {SubmitState::REJECTED, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID, 0, 0};
    }

    // Admit done before modifying the mission's single parameter slot or firing the gate.
    CompletionReservation reservation{};
    if (!reserve(writer, 1, reservation)) {
        const int32_t error =
            writer.error_code() != SIMPLER_ERROR_NONE ? writer.error_code() : SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW;
        publish(writer);
        return {SubmitState::REJECTED, error, 0, 0};
    }
    if (!commit(writer, reservation, event_token(mission->done.address, SIMPLER_CCU_EVENT_MASK))) {
        finish(writer, reservation, 0);
        fail(writer, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
        publish(writer);
        return {SubmitState::REJECTED, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED, 0, 0};
    }
    if (!finish(writer, reservation, 1)) {
        fail(writer, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
        publish(writer);
        return {SubmitState::PARTIAL_FAILURE, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED, 0, 1};
    }
    publish(writer);

    auto *destination = reinterpret_cast<volatile __gm__ uint8_t *>(mission->parameter_addr);
    const auto *source = reinterpret_cast<const uint8_t *>(request.data);
    for (uint64_t i = 0; i < request.size; ++i)
        destination[i] = source[i];
#if defined(__CCE_AICORE__)
    static_assert(SIMPLER_CCU_EVENT_MASK == pto::comm::ccu::CCU_GATE_MASK);
    dcci(const_cast<__gm__ uint8_t *>(destination), cache_line_t::ENTIRE_DATA_CACHE);
    dsb(DSB_DDR);
    pto::comm::CkeTrigger(mission->trigger.address, pto::comm::ccu::CCU_GATE_MASK, nullptr);
#else
    // Host tests model the CKE slot in ordinary memory.
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    *reinterpret_cast<volatile uint64_t *>(mission->trigger.address) = (uint64_t{1} << 63) | SIMPLER_CCU_EVENT_MASK;
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
    return {SubmitState::ACCEPTED, SIMPLER_ERROR_NONE, 1, 1};
}

}  // namespace ccu

using ccu::submit_request;

}  // namespace simpler::comm::async

using simpler::comm::async::ccu::CcuTrigger;

// PyPTO emits this typed call for native CCU kernels.
template <typename Context, size_t N>
inline __aicore__ bool submit_ccu_mission(
    Context &ctx, const __gm__ CommContext *domain, uint32_t ccu_id, const simpler::ccu::CcuCallArg (&args)[N]
) {
    return send_request_entry(ctx, CcuTrigger(domain, ccu_id, args));
}
