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

// CPU launch bookkeeping only. Payload computation and movement remain PTO operations.
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <pto/cpu/linx/runtime.hpp>
#include <wse/group.h>

namespace {
namespace operator_linx {
struct Session {
    std::shared_ptr<pto::linx_cpu::CoreContext> core = std::make_shared<pto::linx_cpu::CoreContext>();
    unsigned entered = 0;
    unsigned departed = 0;
};
struct Registry {
    std::mutex mutex;
    std::map<void *, std::shared_ptr<Session>> sessions;
};
inline Registry &registry() {
    static Registry value;
    return value;
}
inline std::shared_ptr<Session> acquire(void *key, unsigned pe) {
    auto &pool = registry();
    std::lock_guard lock(pool.mutex);
    auto found = pool.sessions.find(key);
    if (found == pool.sessions.end()) {
        auto fresh = std::make_shared<Session>();
        found = pool.sessions.emplace(key, fresh).first;
    }
    auto &entry = found->second;
    if (entry->entered & (1u << pe)) throw std::logic_error("LINX Core4 PE entered the same block twice");
    entry->entered |= 1u << pe;
    return entry;
}
inline void release(void *key, const std::shared_ptr<Session> &session, unsigned pe) {
    auto &pool = registry();
    std::lock_guard lock(pool.mutex);
    session->departed |= 1u << pe;
    if (session->departed == session->entered) {
        const auto found = pool.sessions.find(key);
        if (found != pool.sessions.end() && found->second == session) pool.sessions.erase(found);
    }
}
inline void fail(pto::linx_cpu::CoreContext &core, std::exception_ptr error) {
    std::lock_guard lock(core.mutex);
    if (!core.error) core.error = error;
    core.changed.notify_all();
}
inline std::exception_ptr depart(pto::linx_cpu::CoreContext &core, unsigned pe) {
    std::lock_guard lock(core.mutex);
    core.finished |= 1u << pe;
    pto::linx_cpu::retireSharedExchanges(core);
    if ((core.arrived || core.barrierArrived) && !core.error)
        core.error = std::make_exception_ptr(std::invalid_argument("LINX Core4 participant left a collective"));
    if (core.finished == core.activeMask && !core.error) {
        for (const auto &[key, exchange] : core.sharedExchanges) {
            (void)key;
            if (!exchange->cells.empty() && !exchange->ready) {
                core.error =
                    std::make_exception_ptr(std::invalid_argument("LINX Core4 has an incomplete Shared writer"));
                break;
            }
        }
    }
    core.changed.notify_all();
    return core.error;
}
template <class Function>
void invoke(const int64_t *args, Function body) {
    const auto *local = reinterpret_cast<const LocalContext *>(args[SPMD_LOCAL_CONTEXT_INDEX]);
    const auto pe = get_pe_id();
    if (!local || !local->block_group.context || local->block_group.size != 4 || pe < 0 || pe >= 4 ||
        local->block_group.rank != static_cast<unsigned>(pe) ||
        pto::linx_cpu::threadIndex() != static_cast<unsigned>(pe))
        throw std::invalid_argument("LINX Core4 requires the existing four physical WSE PEs");
    auto *key = local->block_group.context;
    auto session = acquire(key, static_cast<unsigned>(pe));
    auto *previous = pto::linx_cpu::currentCore;
    pto::linx_cpu::currentCore = session->core.get();
    try {
        // The runtime's bounded Block barrier admits the full cohort before PTO can wait on peers.
        wse::init_block_group(args).sync();
        body();
    } catch (...) {
        fail(*session->core, std::current_exception());
    }
    auto error = depart(*session->core, static_cast<unsigned>(pe));
    pto::linx_cpu::currentCore = previous;
    release(key, session, static_cast<unsigned>(pe));
    if (error) std::rethrow_exception(error);
}
}  // namespace operator_linx
}  // namespace
