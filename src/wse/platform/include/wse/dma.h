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

#include "intrinsic.h"
#include "sram_access.h"
#include "wse/dma_counter.h"
#include "wse/dma_types.h"
#include "wse/group_types.h"
#include <chrono>
#include <stdexcept>

namespace wse {
inline const DmaPort &dma_port(const int64_t *args) {
    const auto *global = reinterpret_cast<const GlobalContext *>(args[SPMD_GLOBAL_CONTEXT_INDEX]);
    if (!global || !global->dma.engine || get_core_id() < 0) throw std::logic_error("WSE DMA requires an active PE");
    return global->dma;
}

namespace detail {
inline uintptr_t output_slot(const int64_t *args, const Tensor &output) {
    return (reinterpret_cast<uintptr_t>(&output) - static_cast<uintptr_t>(args[0])) / sizeof(Tensor);
}

inline void
trace_output(const int64_t *args, const Tensor &output, uint32_t offset, uint32_t bytes, uint64_t request_id) {
    const auto &ctx = *reinterpret_cast<const LocalContext *>(args[SPMD_LOCAL_CONTEXT_INDEX]);
    const auto &trace = ctx.output_trace;
    if (trace.record)
        trace.record(
            trace.context, {static_cast<uint32_t>(ctx.task_ref), static_cast<uint32_t>(ctx.block_idx),
                            static_cast<uint32_t>(output_slot(args, output)), static_cast<uint32_t>(ctx.core_id),
                            get_pe_id(), offset, bytes, request_id}
        );
}

inline bool dma_has_tickets(const int64_t *args) {
    const auto &port = dma_port(args);
    return port.has_tickets(port.engine, get_pe_id());
}
}  // namespace detail

// Issue SRAM pushes on the source Core and home-GM prefetches on the destination Core.
inline DmaEvent dma_copy_async(const int64_t *args, const DmaTransfer &transfer) {
    const auto &port = dma_port(args);
    return port.submit(port.engine, get_pe_id(), transfer);
}

namespace detail {
// DMA and synchronous stores share one byte limit per original output view.
template <typename Write>
inline void write_output(const int64_t *args, const Tensor &output, uint64_t bytes, uint64_t dst_offset, Write write) {
    const auto *local = reinterpret_cast<const LocalContext *>(args[SPMD_LOCAL_CONTEXT_INDEX]);
    // The executor packs this Block's Tensor arguments contiguously. Match
    // the descriptor itself, never a data address that another view may alias.
    const auto address = reinterpret_cast<uintptr_t>(&output);
    const auto slot = output_slot(args, output);
    if (!local || slot >= 32 || !(local->output_mask & (uint32_t{1} << slot)) ||
        static_cast<uintptr_t>(args[slot]) != address)
        throw std::invalid_argument("WSE output write requires an original output argument");
    uint64_t dst = 0, extent = 0;
    if (!bytes || !output.is_contiguous || !tensor_span(output, dst, extent) || dst_offset > extent ||
        bytes > extent - dst_offset)
        throw std::out_of_range("WSE output write exceeds a contiguous output");
    const uint64_t counter = local->output_counters ? local->output_counters[slot] : 0;
    dst += dst_offset;
    if (!counter) return write(dst, counter);

    // Each view has its own byte budget, including views that share a counter.
    auto *issued = local->issued_bytes + slot;
    const auto limit = extent - bytes;
    if (local->thread_num == 1) {
        if (*issued > limit) throw std::out_of_range("WSE output notification exceeds its view");
        write(dst, counter);
        *issued += bytes;
        return;
    }
    // Reserve before issuing. A rejected operation returns its bytes.
    auto prior = __atomic_load_n(issued, __ATOMIC_RELAXED);
    do {
        if (prior > limit) throw std::out_of_range("WSE output notification exceeds its view");
    } while (!__atomic_compare_exchange_n(issued, &prior, prior + bytes, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
    try {
        write(dst, counter);
    } catch (...) {
        __atomic_fetch_sub(issued, bytes, __ATOMIC_RELAXED);
        throw;
    }
}

}  // namespace detail

// Only writes contributing to the final output use this helper. Both offsets
// and lengths are in bytes. AUTO outputs use the same DMA without a counter.
inline DmaEvent dma_with_notify_async(
    const int64_t *args, const Tensor &output, uint64_t src, uint64_t bytes, uint64_t dst_offset = 0
) {
    DmaEvent event{};
    detail::write_output(args, output, bytes, dst_offset, [&](uint64_t dst, uint64_t counter) {
        event = dma_copy_async(args, {dst, src, 1, bytes, 0, 0, counter});
        if (counter) detail::trace_output(args, output, dst_offset, bytes, event.id);
    });
    return event;
}

inline bool dma_test(const int64_t *args, DmaEvent event) {
    const auto &port = dma_port(args);
    return port.test(port.engine, event);
}

// Consumes the ticket. WSESim conservatively completes the transfer before
// releasing the source. A home-GM prefetch is readable locally on return.
inline void dma_wait_source(const int64_t *args, DmaEvent event) {
    const auto &port = dma_port(args);
    port.wait_source(port.engine, event);
}

// Each synchronous copy releases only its own source and submission slot.
inline void dma_copy_sync(const int64_t *args, const DmaTransfer &transfer) {
    dma_wait_source(args, dma_copy_async(args, transfer));
}

inline void
dma_with_notify_sync(const int64_t *args, const Tensor &output, uint64_t src, uint64_t bytes, uint64_t dst_offset = 0) {
    dma_wait_source(args, dma_with_notify_async(args, output, src, bytes, dst_offset));
}

// A subscription is local to the receiving Core. It owns no DMA slot and never resets the counter.
class DmaSubscription {
    friend DmaSubscription dma_subscribe(const int64_t *, uint64_t, uint64_t);
    friend bool dma_test(const int64_t *, DmaSubscription);
    friend void dma_wait_notify(const int64_t *, DmaSubscription);
    DmaSubscription(void *engine, uint64_t address, uint32_t threshold) :
        engine_(engine),
        counter_(reinterpret_cast<const uint32_t *>(address)),
        threshold_(threshold) {}
    void *engine_;
    const uint32_t *counter_;
    uint32_t threshold_;
    bool bounded_ = false;

public:
    // A collective sender may exit silently even when no barrier Group is bound.
    DmaSubscription with_group_timeout() const {
        auto copy = *this;
        copy.bounded_ = true;
        return copy;
    }
};

// expect_cnt is the absolute cumulative byte count. Subscribing never changes it.
inline DmaSubscription dma_subscribe(const int64_t *args, uint64_t address, uint64_t expect_cnt) {
    if (expect_cnt > UINT32_MAX) throw std::out_of_range("WSE DMA byte threshold exceeds counter capacity");
    const auto &port = dma_port(args);
    const auto *global = reinterpret_cast<const GlobalContext *>(args[SPMD_GLOBAL_CONTEXT_INDEX]);
    const auto &access = *reinterpret_cast<const SramAccess *>(global->sram_base + global->sram_access_offset);
    SramView view{};
    if (address % alignof(uint32_t) ||
        !resolve_sram(global->sram_base, access, address, sizeof(uint32_t), view, get_core_id()))
        throw std::out_of_range("WSE DMA subscription requires an aligned local SRAM counter");
    return DmaSubscription(port.engine, address, static_cast<uint32_t>(expect_cnt));
}

inline bool dma_test(const int64_t *args, DmaSubscription sub) {
    if (dma_port(args).engine != sub.engine_) throw std::logic_error("WSE DMA subscription belongs to another Core");
    return __atomic_load_n(sub.counter_, __ATOMIC_ACQUIRE) >= sub.threshold_;
}

inline void dma_wait_notify(const int64_t *args, DmaSubscription sub) {
    if (dma_test(args, sub)) return;
    const auto *local = reinterpret_cast<const LocalContext *>(args[SPMD_LOCAL_CONTEXT_INDEX]);
    if (!local || !local->run_failed) throw std::logic_error("WSE DMA wait requires a live run");
    // A Group peer can exit without publishing its bytes or reporting an error.
    // Bound the wait independently of scheduler cancellation, as for Group barriers.
    using Clock = std::chrono::steady_clock;
    const auto deadline = (sub.bounded_ || local->group_count) ?
                              Clock::now() + std::chrono::seconds(GROUP_WAIT_SECONDS) :
                              Clock::time_point::max();
    detail::wait_counter(sub.counter_, sub.threshold_, *local->run_failed, deadline);
}
}  // namespace wse
