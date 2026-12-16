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
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace direct_sram {
struct Source {
    uint64_t address, extent;
    uint32_t device, core;
};
struct Observation {
    uint64_t source, extent, relative, address, reads, logical_payload_bytes;
    uint32_t device, core, consumer, reserved;
};
static_assert(sizeof(Source) == 24 && offsetof(Source, device) == 16);
static_assert(sizeof(Observation) == 64 && offsetof(Observation, device) == 48);
static_assert(std::is_trivially_copyable_v<Source> && std::is_standard_layout_v<Source>);
static_assert(std::is_trivially_copyable_v<Observation> && std::is_standard_layout_v<Observation>);

// A physical window directory may be consumed in interleaved logical order.
struct Group {
    uint8_t *local;
    uint64_t extent;
    unsigned members;
    const Source *sources;
    Observation *observations;
    unsigned pe, device, interleave, row_stride;

    const Source &source(unsigned member) const {
        if (member >= members || !interleave || !row_stride || member / interleave >= row_stride) __builtin_trap();
        return sources[(member % interleave) * row_stride + member / interleave];
    }
    uint64_t
    peer_address(unsigned member, uint64_t reference, uint64_t rows, uint64_t row_bytes, uint64_t stride) const {
        const auto base = reinterpret_cast<uint64_t>(local);
        if (!rows || !row_bytes || stride < row_bytes || reference < base) __builtin_trap();
        const auto relative = reference - base;
        const auto &entry = source(member);
        if (entry.device / 4 != device / 4 || relative > extent || relative > entry.extent ||
            row_bytes > entry.extent - relative || rows - 1 > (entry.extent - relative - row_bytes) / stride ||
            relative > UINT64_MAX - entry.address)
            __builtin_trap();
        return entry.address + relative;
    }
    // Called after the PTO load. Counts describe logical payload, not instrumentation.
    void observe(unsigned member, uint64_t reference, uint64_t rows, uint64_t row_bytes, uint64_t stride) const {
        const auto address = peer_address(member, reference, rows, row_bytes, stride);
        const auto &entry = source(member);
        auto &record = observations[pe * members + member];
        record.source = entry.address;
        record.extent = entry.extent;
        record.relative = reference - reinterpret_cast<uint64_t>(local);
        record.address = address;
        record.reads = 1;
        record.logical_payload_bytes = rows * row_bytes;
        record.device = entry.device;
        record.core = entry.core;
        record.consumer = device;
        record.reserved = 0;
    }
};
}  // namespace direct_sram
