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

#include "aicpu/cache_maintenance.h"
#include "backend/rdma/rdma_completion_scheduler.h"
#include "comm/async/arch_backends.h"
#include "constants.h"
#include "platform_comm/async/io.h"

namespace simpler::comm::async {

// One serialized wait-list consumer shares queue progress across tasks in a run.
struct CompletionPollContext {
    simpler::rdma::InDieCompletionCache rdma;

    void reset_for_reuse() { rdma.init_empty(); }
};

// The counter cache-line hint is valid for one scan of one task's conditions.
class CompletionPoller {
public:
    explicit CompletionPoller(CompletionPollContext &context) :
        context_(context) {}

    CompletionPollResult test(const CompletionToken &token) {
        const auto type = static_cast<CompletionType>(token.completion_type);
        if (type == CompletionType::COUNTER && token.addr != 0) {
            const uintptr_t line = cache_line(token.addr);
            if (line != last_counter_line_) {
                cache_invalidate_range(reinterpret_cast<const void *>(line), sizeof(uint32_t));
                last_counter_line_ = line;
            }
        } else if (type == CompletionType::SDMA_EVENT_RECORD && token.addr != 0) {
            cache_invalidate_range(reinterpret_cast<const void *>(cache_line(token.addr)), CHIP_ALIGN_SIZE);
        }
        HostAtomicIo io;
        return poll_completion(token, io, simpler::rdma::InDiePollEnv{token, context_.rdma});
    }

    void retire(const CompletionToken &token) {
        retire_completion(token, simpler::rdma::InDiePollEnv{token, context_.rdma});
    }

private:
    static uintptr_t cache_line(uint64_t addr) {
        return static_cast<uintptr_t>(addr) & ~(uintptr_t(CHIP_ALIGN_SIZE) - 1u);
    }

    CompletionPollContext &context_;
    uintptr_t last_counter_line_{static_cast<uintptr_t>(-1)};
};

}  // namespace simpler::comm::async
