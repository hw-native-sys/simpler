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

#include "comm/async/backends/rdma/detail/aicpu_device.h"
#include "comm/async/backends/rdma/detail/cursor.h"
#include "platform_comm/async/completion_token.h"

namespace simpler::rdma {

// One wait-list consumer advances a queue for all tasks in a run. A raw
// cancellation record outside the list instead owns an isolated cursor.
class InDiePollEnv {
public:
    InDiePollEnv(const comm::async::CompletionToken &token, InDieCompletionCache &cache) :
        token_(token),
        cache_(&cache),
        cursor_(nullptr),
        epoch_(1) {}

    InDiePollEnv(const comm::async::CompletionToken &token, InDieCompletionCursor &cursor, uint64_t epoch) :
        token_(token),
        cache_(nullptr),
        cursor_(&cursor),
        epoch_(epoch) {}

    InDieCompletionCursor &in_die_cursor() const {
        if (cache_ == nullptr) return *cursor_;
        return cache_->cursor_for(token_.backend_cookie, static_cast<uint32_t>(token_.addr >> 32), epoch_);
    }
    uint64_t in_die_epoch() const { return epoch_; }
    InDieAicpuDevice &in_die_device() { return device_; }
    void in_die_retire() const {
        if (cursor_ != nullptr) *cursor_ = {};
    }

private:
    const comm::async::CompletionToken &token_;
    InDieCompletionCache *cache_;
    InDieCompletionCursor *cursor_;
    uint64_t epoch_;
    InDieAicpuDevice device_{};
};

}  // namespace simpler::rdma
