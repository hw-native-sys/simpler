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
#include "launch.h"
#include "sram_access.h"
#include "wse/write_notify.h"
#include <atomic>
#include <cstring>
#include <stdexcept>

namespace wse {
inline bool has_calendar_row(const WseNodePlan &plan) { return plan.entry || plan.comm_index; }

inline void validate_comm_row(
    const WseCommPlan &plan, uint32_t core, const SramRegion *storage, uint32_t cores, const Tensor *tensors
) {
    const auto &t = plan.transfer;
    if (plan.dst_core >= cores || !t.rows || !t.row_bytes || (t.rows > 1 && t.dst_stride_bytes < t.row_bytes))
        throw std::invalid_argument("invalid WSE communication destination or layout");

    auto check = [&](uint32_t owner, uint64_t start, uint64_t bytes) {
        const auto &region = storage[owner];
        if (start < region.base || start >= region.runtime_base || bytes > region.runtime_base - start)
            throw std::invalid_argument("WSE communication operand outside its Core's application SRAM");
    };
    auto span = [&](uint32_t owner, const Tensor &tensor, uint64_t start, uint64_t stride) {
        uint64_t base, bytes;
        if (!tensor_span(tensor, base, bytes) || start != base || t.row_bytes > bytes ||
            (t.rows > 1 && stride > (bytes - t.row_bytes) / (t.rows - 1)))
            throw std::invalid_argument("WSE communication exceeds its Tensor view");
        check(owner, start, (t.rows - 1) * stride + t.row_bytes);
    };
    span(core, tensors[0], t.src, t.src_stride_bytes);
    span(plan.dst_core, tensors[1], t.dst, t.dst_stride_bytes);
    if (plan.kind == WseCommKind::WRITE_WITH_NOTIFY) {
        if (plan.dst_core == core) throw std::invalid_argument("WSE WriteWithNotify requires distinct Cores");
        check(plan.dst_core, t.notify_address, sizeof(uint32_t));
        write_notify_bytes(t);
        return;
    }
    if (core != plan.dst_core || t.notify_address)
        throw std::invalid_argument("WSE local communication requires a single Core and no counter");
    if (plan.kind == WseCommKind::ALIAS) {
        if (t.dst != t.src || (t.rows > 1 && t.src_stride_bytes != t.dst_stride_bytes))
            throw std::invalid_argument("WSE alias requires identical source and destination");
    } else if (plan.kind != WseCommKind::LOCAL_COPY || (t.rows > 1 && t.src_stride_bytes < t.row_bytes) ||
               local_copy_overlaps(t.src, t.dst, t)) {
        throw std::invalid_argument("WSE local copy requires disjoint source and destination");
    }
}

}  // namespace wse
