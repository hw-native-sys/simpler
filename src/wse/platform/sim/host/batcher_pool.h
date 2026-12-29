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

#include "urma_transport.h"
#include <map>
#include <optional>
#include <stdexcept>

namespace wse {
inline constexpr uint64_t BatcherAlignment = 128;

inline constexpr uint64_t batcher_rounded_bytes(uint64_t bytes) {
    return (bytes + BatcherAlignment - 1) / BatcherAlignment * BatcherAlignment;
}

inline bool same_batcher_grant(UrmaTransport::Grant a, UrmaTransport::Grant b) {
    return a.offset == b.offset && a.bytes == b.bytes && a.generation == b.generation;
}

// The run's communication service owns this variable-length interval pool.
// Peer admission and ordering remain with the request state machine.
class BatcherPool {
    uint64_t capacity_, serial_ = 0;
    std::map<uint64_t, uint64_t> free_;
    std::map<uint64_t, UrmaTransport::Grant> allocated_;

public:
    explicit BatcherPool(uint64_t capacity) :
        capacity_(capacity) {
        free_[0] = capacity;
    }
    void check_size(uint64_t bytes) const {
        if (!bytes || batcher_rounded_bytes(bytes) > capacity_)
            throw std::out_of_range("WSE URMA payload exceeds Batcher capacity");
    }
    std::optional<UrmaTransport::Grant> allocate(uint64_t bytes) {
        check_size(bytes);
        const auto size = batcher_rounded_bytes(bytes);
        for (auto it = free_.begin(); it != free_.end(); ++it) {
            if (it->second < size) continue;
            if (serial_ == UINT64_MAX) throw std::overflow_error("WSE URMA grant generation exhausted");
            const UrmaTransport::Grant grant{it->first, bytes, ++serial_};
            const auto rest = it->second - size;
            free_.erase(it);
            if (rest) free_[grant.offset + size] = rest;
            allocated_.emplace(grant.offset, grant);
            return grant;
        }
        return {};
    }
    void release(UrmaTransport::Grant grant) {
        const auto found = allocated_.find(grant.offset);
        if (found == allocated_.end() || !same_batcher_grant(found->second, grant))
            throw std::logic_error("stale WSE URMA grant");
        allocated_.erase(found);
        auto offset = grant.offset;
        auto size = batcher_rounded_bytes(grant.bytes);
        auto next = free_.lower_bound(offset);
        if (next != free_.begin()) {
            auto prev = std::prev(next);
            if (prev->first + prev->second == offset) {
                offset = prev->first;
                size += prev->second;
                free_.erase(prev);
            }
        }
        if (next != free_.end() && offset + size == next->first) {
            size += next->second;
            free_.erase(next);
        }
        free_.emplace(offset, size);
    }
    bool empty() const { return allocated_.empty(); }
};
}  // namespace wse
