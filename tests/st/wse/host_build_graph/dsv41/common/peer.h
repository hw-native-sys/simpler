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
#include "peer_binding.h"
#include "tensor.h"
#include <pto/pto-inst.hpp>
#include <wse/group.h>
#include <wse/pipe_sync.h>

namespace peer {
// The valid-column mask makes tails exact, including packed query records and
// headers.
inline void copy_bytes(void *destination, const void *source, uint64_t bytes) {
    auto *dst = reinterpret_cast<uint8_t *>(destination);
    auto *src = reinterpret_cast<const uint8_t *>(source);
    while (bytes) {
        const auto count = bytes < 128 ? bytes : 128;
        pto::VecTileM16<uint8_t, 1, 128, 1, pto::DYNAMIC> value(count);
        pto::global_tensor<uint8_t, pto::RowMajor<1, 128>> from(const_cast<uint8_t *>(src)), to(dst);
        pto::TLOAD(value, from);
        pto::TSTORE(to, value);
        src += count;
        dst += count;
        bytes -= count;
    }
}

inline void copy_tensor(const Tensor &source, uint8_t *destination, unsigned pe) {
    const unsigned last = source.ndims - 1;
    if (source.strides[last] != 1) __builtin_trap();
    const uint64_t element = get_element_size(source.dtype), width = source.shapes[last] * element;
    const auto *base = reinterpret_cast<const uint8_t *>(source.buffer.addr) + source.start_offset * element;
    uint64_t rows = 1;
    for (unsigned dim = 0; dim < last; ++dim)
        rows *= source.shapes[dim];
    for (uint64_t row = pe; row < rows; row += 4) {
        uint64_t index = row, offset = 0;
        for (unsigned dim = last; dim-- > 0;) {
            offset += (index % source.shapes[dim]) * source.strides[dim];
            index /= source.shapes[dim];
        }
        peer::copy_bytes(destination + row * width, base + offset * element, width);
    }
}

// Each PE owns a disjoint byte interval. Mask the last tile so adjacent fields stay intact.
inline void zero_bytes(void *destination, uint64_t bytes, unsigned pe) {
    auto *dst = static_cast<uint8_t *>(destination);
    const uint64_t end = bytes * (pe + 1) / 4;
    for (uint64_t start = bytes * pe / 4; start < end; start += 128) {
        const auto width = end - start < 128 ? end - start : 128;
        pto::VecTileM16<uint8_t, 1, 128, 1, pto::DYNAMIC> value(width);
        pto::TEXPANDS(value, uint8_t{0});
        pto::global_tensor<uint8_t, pto::RowMajor<1, 128>> output(dst + start);
        pto::TSTORE(output, value);
    }
}

// An ordered peer view, analogous to the source cooperative::Group address
// view. Local groups use admitted SRAM bases; mixed groups select each actual
// source endpoint. Host completion orders foreign publication and buffer reuse.
struct Group {
    uint8_t *local;
    uint64_t extent;
    unsigned logical_rank;
    unsigned members;
    const uint64_t *local_bases = nullptr;
    const wse::Group *barrier = nullptr;
    const Endpoint *endpoints = nullptr;
    unsigned device_id = 0;

    unsigned size() const { return members; }
    unsigned rank() const { return logical_rank; }
    void sync() const {
        // Reject an attempted cross-Device barrier instead of silently making it a
        // no-op.
        if (!barrier) __builtin_trap();
        barrier->sync();
    }
    uint64_t peer_address(unsigned member, uint64_t reference, uint64_t bytes = 0) const {
        if (member >= members) __builtin_trap();
        const auto relative = offset(reinterpret_cast<const void *>(reference), bytes);
        if (endpoints) {
            const auto &source = endpoints[member];
            if (relative > source.extent || bytes > source.extent - relative) __builtin_trap();
            const auto base = source.sram_visible ? source.sram : source.published;
            if (!base || relative > UINT64_MAX - base) __builtin_trap();
            return base + relative;
        }
        if (is_local()) return local_bases[member] + relative;
        __builtin_trap();
    }
    bool is_local() const { return local_bases != nullptr; }
    bool has_barrier() const { return barrier != nullptr; }
    uint64_t offset(const void *address, uint64_t bytes = 0) const {
        const auto base = reinterpret_cast<uint64_t>(local);
        const auto value = reinterpret_cast<uint64_t>(address);
        if (value < base || value - base > extent || bytes > extent - (value - base)) __builtin_trap();
        return value - base;
    }
    void publish(const void *reference, uint64_t bytes) const {
        if (is_local()) return;
        if (!endpoints || logical_rank >= members) __builtin_trap();
        const auto &own = endpoints[logical_rank];
        const auto relative = offset(reference, bytes);
        if (own.device_id != device_id || relative > own.extent || bytes > own.extent - relative) __builtin_trap();
        if (!own.published) return;
        if (relative > UINT64_MAX - own.published) __builtin_trap();
        copy_bytes(reinterpret_cast<void *>(own.published + relative), reference, bytes);
        pipe_sync();
    }
    void publish_striped(const void *reference, uint64_t bytes, unsigned pe, unsigned pes = 4) const {
        if (!pes || pe >= pes) __builtin_trap();
        const auto first = bytes * pe / pes, last = bytes * (pe + 1) / pes;
        publish(reinterpret_cast<const uint8_t *>(reference) + first, last - first);
    }
};
// Readiness and acknowledgement for foreign sources are explicit invocation
// completion edges. A barrier, when supplied, covers only declared local
// members.
inline Group mixed_group(
    uint8_t *local, uint64_t extent, unsigned rank, unsigned members, const Endpoint *endpoints, unsigned device_id,
    const wse::Group *barrier = nullptr
) {
    if (!local || !extent || !endpoints || !members || rank >= members) __builtin_trap();
    Group group{local, extent, rank, members};
    group.endpoints = endpoints;
    group.device_id = device_id;
    group.barrier = barrier;
    return group;
}
// Publish only the rows/columns produced by the invoking PE. A nonzero block
// size retains cyclic N-block ownership; zero selects consecutive column
// stripes.
inline void publish_rows(
    const Group &group, const void *reference, uint64_t rows, uint64_t row_bytes, uint64_t stride_bytes, unsigned pe,
    uint64_t block_bytes = 0
) {
    if (pe >= 4 || stride_bytes < row_bytes) __builtin_trap();
    auto *source = reinterpret_cast<const uint8_t *>(reference);
    for (uint64_t row = 0; row < rows; ++row) {
        if (block_bytes) {
            for (uint64_t column = block_bytes * pe; column < row_bytes; column += 4 * block_bytes) {
                const auto bytes = row_bytes - column < block_bytes ? row_bytes - column : block_bytes;
                group.publish(source + row * stride_bytes + column, bytes);
            }
        } else {
            const auto first = row_bytes * pe / 4, last = row_bytes * (pe + 1) / 4;
            group.publish(source + row * stride_bytes + first, last - first);
        }
    }
}
inline void publish_rows_for_receivers(
    const Group &group, const void *reference, uint64_t rows, uint64_t row_bytes, uint64_t stride_bytes, unsigned pe,
    unsigned first_owner, unsigned owners_per_row, uint64_t chunk_bytes
) {
    if (pe >= 4 || !group.endpoints || first_owner >= group.members || !chunk_bytes || stride_bytes < row_bytes ||
        row_bytes != 4 * owners_per_row * chunk_bytes)
        __builtin_trap();
    const auto *source = reinterpret_cast<const uint8_t *>(reference);
    for (uint64_t row = 0; row < rows; ++row)
        for (unsigned chunk = 0; chunk < owners_per_row; ++chunk) {
            const auto owner = (first_owner + row * owners_per_row + chunk) % group.members;
            if (group.endpoints[owner].sram_visible) continue;
            if (!group.endpoints[group.rank()].published) __builtin_trap();
            group.publish(source + row * stride_bytes + pe * (row_bytes / 4) + chunk * chunk_bytes, chunk_bytes);
        }
}

}  // namespace peer

// Discontiguous bounded source regions.
namespace peer_regions {
struct Region {
    uint64_t source, published, extent, offset;
    uint32_t member, device, core, sram_visible;
};
static_assert(sizeof(Region) == 48 && offsetof(Region, member) == 32);
static_assert(std::is_trivially_copyable_v<Region> && std::is_standard_layout_v<Region>);
// Logical source-member coordinates are metadata. Every payload pointer is
// resolved against exactly one actual bounded source region before PTO use.
struct Group {
    uint8_t *local;
    unsigned logical_rank, members, region_count, device;
    const Region *regions;
    const wse::Group *barrier;
    unsigned size() const { return members; }
    unsigned rank() const { return logical_rank; }
    bool has_barrier() const { return barrier != nullptr; }
    void sync() const {
        if (!barrier) __builtin_trap();
        barrier->sync();
    }
    unsigned find(unsigned member, uint64_t offset, uint64_t bytes) const {
        if (member >= members || !bytes) __builtin_trap();
        unsigned found = region_count;
        uint64_t extent = UINT64_MAX;
        for (unsigned index = 0; index < region_count; ++index) {
            const auto &region = regions[index];
            if (region.member == member && offset >= region.offset && offset - region.offset <= region.extent &&
                bytes <= region.extent - (offset - region.offset) && region.extent < extent) {
                found = index;
                extent = region.extent;
            }
        }
        if (found == region_count) __builtin_trap();
        return found;
    }
    uint64_t segment_source(unsigned member, uint64_t offset, uint64_t bytes) const {
        const auto &region = regions[find(member, offset, bytes)];
        const auto base = region.sram_visible ? region.source : region.published;
        if (!base || offset - region.offset > UINT64_MAX - base) __builtin_trap();
        return base + offset - region.offset;
    }
};
}  // namespace peer_regions
