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
#include "wse/tensor_byte_layout.h"

namespace wse {
inline constexpr uint32_t UrmaSlotsPerPe = 2;
enum class UrmaOperation : uint32_t { Write = 0, Read = 1 };

// A rank indexes the current grouped submission, not a physical Device ID.
// Both payload addresses and optional Notify are owning-Device L2 PA
// (local simulated byte addresses), never native pointers or L3 VA.
// Write issues at the source; Read issues at the destination. The issuing
// Device is implicit. Source rows may overlap; destination rows must be disjoint.
// A nonzero Notify address identifies a destination application SRAM uint32_t
// counter. Each completed destination DMA segment adds its actual byte count.
struct UrmaTransfer {
    uint64_t dst, src, rows, row_bytes, src_stride_bytes, dst_stride_bytes;
    uint64_t notify_address = 0;
    uint32_t peer_rank;
    UrmaOperation operation = UrmaOperation::Write;
};

// Created by the executing PE from its current boundary arguments.
inline constexpr uint32_t UrmaTensorContiguous = 1u;
inline constexpr uint32_t UrmaTensorLocal = 4u;
inline constexpr uint32_t UrmaAccessRead = 1u;
inline constexpr uint32_t UrmaAccessWrite = 2u;

struct UrmaTensor {
    uint64_t address{}, bytes{}, engine{};
    uint32_t rank{}, flags{};
    // Offset from the original canonical view; address/bytes select a bounded subview.
    uint64_t offset{};
    uint32_t access{};
    TensorByteLayout layout{};
};

struct UrmaTensorTransfer {
    UrmaTensor dst, src;
    uint64_t rows, row_bytes, src_stride_bytes, dst_stride_bytes;
    UrmaTensor notify;
    UrmaOperation operation;

    // Keep raw-address brace initialization of urma_submit unambiguous.
    UrmaTensorTransfer(
        UrmaTensor dst, UrmaTensor src, uint64_t rows, uint64_t row_bytes, uint64_t src_stride_bytes,
        uint64_t dst_stride_bytes, UrmaTensor notify = {}, UrmaOperation operation = UrmaOperation::Write
    ) :
        dst(dst),
        src(src),
        rows(rows),
        row_bytes(row_bytes),
        src_stride_bytes(src_stride_bytes),
        dst_stride_bytes(dst_stride_bytes),
        notify(notify),
        operation(operation) {}
};

struct UrmaEvent {
    uint32_t slot;
    uint64_t id, engine;
};

// A value-only subscription scoped to one run and receiving Core.
class UrmaSubscription {
    friend class UrmaEngine;
    UrmaSubscription(uint64_t address, const uint32_t *counter, uint64_t engine, uint32_t threshold, uint32_t core) :
        address_(address),
        counter_(counter),
        engine_(engine),
        threshold_(threshold),
        core_(core) {}
    uint64_t address_;
    const uint32_t *counter_;
    uint64_t engine_;
    uint32_t threshold_, core_;
};

struct UrmaPort {
    void *engine;
    UrmaEvent (*submit)(void *, uint32_t worker, uint64_t task, const UrmaTransfer &);
    bool (*test)(void *, uint32_t worker, UrmaEvent);
    void (*wait_source)(void *, uint32_t worker, UrmaEvent);
    UrmaSubscription (*subscribe)(void *, uint32_t worker, uint64_t task, uint64_t address, uint32_t expect_cnt);
    bool (*test_notify)(void *, uint32_t worker, UrmaSubscription);
    void (*wait_notify)(void *, uint32_t worker, UrmaSubscription);
    bool (*has_tickets)(void *, uint32_t worker);
    void (*cancel)(void *);
    uint64_t identity;
    UrmaTensor (*local_tensor)(
        void *, uint32_t worker, uint64_t native_addr, uint64_t bytes, bool contiguous, const TensorByteLayout &layout
    );
    uint32_t (*peer_rank)(void *, uint32_t device);
};

static_assert(std::is_trivially_copyable_v<UrmaTensor> && std::is_standard_layout_v<UrmaTensor>);
static_assert(std::is_trivially_copyable_v<UrmaTransfer> && std::is_standard_layout_v<UrmaTransfer>);
static_assert(std::is_trivially_copyable_v<UrmaEvent> && std::is_trivially_copyable_v<UrmaPort>);
static_assert(std::is_trivially_copyable_v<UrmaSubscription> && std::is_standard_layout_v<UrmaSubscription>);
}  // namespace wse
