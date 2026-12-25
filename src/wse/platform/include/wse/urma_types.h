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

#include "common/hardware_spec.h"

namespace wse {
inline constexpr uint32_t UrmaSlotsPerPe = 2;
enum class UrmaOperation : uint32_t { Write = 0, Read = 1 };

namespace detail {
// Both forms use a local mirror for the remote operand. Strides are in bytes.
struct UrmaRequest {
    uint64_t dst, src, rows, row_bytes, src_stride_bytes, dst_stride_bytes;
    uint32_t peer_rank;
    UrmaOperation operation;
};
}  // namespace detail

struct UrmaEvent {
    uint32_t slot;
    uint64_t id, engine;
};

struct UrmaPort {
    void *engine;
    UrmaEvent (*submit)(void *, uint32_t worker, const detail::UrmaRequest &);
    bool (*test)(void *, uint32_t worker, UrmaEvent);
    void (*wait_source)(void *, uint32_t worker, UrmaEvent);
    bool (*has_tickets)(void *, uint32_t worker);
    void (*cancel)(void *);
};

static_assert(std::is_trivially_copyable_v<detail::UrmaRequest> && std::is_standard_layout_v<detail::UrmaRequest>);
static_assert(std::is_trivially_copyable_v<UrmaEvent> && std::is_trivially_copyable_v<UrmaPort>);
}  // namespace wse
