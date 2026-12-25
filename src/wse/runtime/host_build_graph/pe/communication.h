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
#include <map>
#include <stdexcept>

namespace wse {
inline bool has_calendar_row(const WseNodePlan &plan) { return plan.entry || plan.comm_index; }

// Each arrival is latched once in the destination Core. Done is a separate
// join of these latches, shared by all sending Blocks of the same HBG node.
struct CommCompletion {
    uint32_t remaining, ready;
};
struct CommArrival {
    CommArrival *next;
    CommCompletion *completion;
    uint64_t counter;
    uint32_t task, id, core, bytes, target, ready, remaining;
};

// A single-row Block needs no stride table. The sender and receiver Cores
// determine whether to notify. An equal-address local move is an alias.
struct Communication {
    uint64_t dst, src;
    CommArrival *arrival;
    uint32_t row_bytes, first_segment;
};
struct CommStride {
    uint64_t rows, src, dst;
};
static_assert(sizeof(Communication) == 32);

inline void validate_comm_row(
    const WseCommPlan &plan, uint32_t core, const SramRegion *storage, uint32_t cores, const Tensor *tensors
) {
    const auto &t = plan.transfer;
    if (plan.dst_core >= cores || !t.rows || !t.row_bytes || t.rows > UINT32_MAX / t.row_bytes ||
        (t.rows > 1 && (t.src_stride_bytes < t.row_bytes || t.dst_stride_bytes < t.row_bytes)))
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
        if (!matches_dma_view(tensor, t.rows, t.row_bytes, stride))
            throw std::invalid_argument("WSE DMA geometry differs from strided view");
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
        if (t.dst != t.src || tensors[0].version != tensors[1].version ||
            (t.rows > 1 && t.src_stride_bytes != t.dst_stride_bytes))
            throw std::invalid_argument("WSE alias requires identical source and destination");
    } else if (plan.kind != WseCommKind::LOCAL_COPY || local_copy_overlaps(t.src, t.dst, t)) {
        throw std::invalid_argument("WSE local copy requires disjoint source and destination");
    }
}

// Validate the actual written intervals, including gaps in strided views.
// A source may be sent to multiple peers and also appear as a local alias,
// but no move may consume another move's write inside the same Task.
class CommRanges {
public:
    void add_destination(const WseCommPlan &plan) {
        const auto &t = plan.transfer;
        for_each_range(t.dst, t.dst_stride_bytes, t, [&](uint64_t begin, uint64_t end) {
            auto it = destinations_.lower_bound(begin);
            if ((it != destinations_.end() && it->first < end) ||
                (it != destinations_.begin() && std::prev(it)->second.end > begin))
                throw std::invalid_argument("overlapping WSE communication destinations");
            destinations_.emplace_hint(it, begin, Range{end, plan.kind == WseCommKind::ALIAS});
        });
    }
    void check_source(const DmaTransfer &t) const {
        for_each_range(t.src, t.src_stride_bytes, t, [&](uint64_t begin, uint64_t end) {
            auto it = destinations_.lower_bound(begin);
            if (it != destinations_.begin()) --it;
            for (; it != destinations_.end() && it->first < end; ++it)
                if (!it->second.alias && it->second.end > begin)
                    throw std::invalid_argument("WSE communication destination overlaps a source");
        });
    }

private:
    // Both Tensor spans and row extents have been checked by validate_comm_row.
    template <class F>
    static void for_each_range(uint64_t base, uint64_t stride, const DmaTransfer &t, F emit) {
        if (stride == t.row_bytes) {
            emit(base, base + t.rows * stride);
            return;
        }
        for (uint64_t row = 0; row < t.rows; ++row) {
            const auto begin = base + row * stride;
            emit(begin, begin + t.row_bytes);
        }
    }
    struct Range {
        uint64_t end;
        bool alias;
    };
    std::map<uint64_t, Range> destinations_;
};

// Each PE owns exactly DmaSlotsPerPe tickets. A compute kernel which does not
// submit its own DMA can run with all managed tickets outstanding.
struct ManagedDma {
    struct Ticket {
        DmaEvent event;
        uint32_t task, segment;
    };
    DmaPort raw;
    Ticket tickets[PE_PER_CORE][DmaSlotsPerPe];
    uint32_t core;
    WseRun *run;
    void issue(uint32_t pe, uint32_t task, const DmaTransfer &transfer, uint32_t first_segment);
    void drain(uint32_t pe);
    bool reap(uint32_t pe);
    DmaPort kernel_port();
};
static_assert(std::is_trivially_copyable_v<CommArrival> && std::is_standard_layout_v<CommArrival>);
static_assert(std::is_trivially_copyable_v<Communication> && std::is_standard_layout_v<Communication>);
static_assert(std::is_trivially_copyable_v<ManagedDma> && std::is_standard_layout_v<ManagedDma>);
}  // namespace wse
