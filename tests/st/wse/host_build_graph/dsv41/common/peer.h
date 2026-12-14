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
        pto::Tile<pto::Location::Vec, uint8_t, 1, 128, pto::BLayout::RowMajor, 1, -1> value(count);
        pto::global_tensor<uint8_t, pto::RowMajor<1, 128>> from(const_cast<uint8_t *>(src)), to(dst);
        pto::TLOAD(value, from);
        pto::TSTORE(to, value);
        src += count;
        dst += count;
        bytes -= count;
    }
}

struct WriteObservation {
    uint64_t target_sram, extent, relative, address, bytes;
    uint32_t source_device, source_core, target_device, target_core;
};
static_assert(sizeof(WriteObservation) == 56);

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
    RouteObservation *observations = nullptr;
    WriteObservation *writes = nullptr, *write_completions = nullptr;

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
            const auto base = source.device_id == device_id ? source.sram : source.published;
            if (!base || relative > UINT64_MAX - base) __builtin_trap();
            if (observations)
                observations[member] = {source.sram,     source.extent, relative,
                                        base + relative, bytes,         source.device_id,
                                        source.core_id,  device_id,     source.device_id != device_id};
            return base + relative;
        }
        if (is_local()) return local_bases[member] + relative;
        __builtin_trap();
    }
    uint64_t peer_write_address(unsigned member, uint64_t reference, uint64_t bytes) const {
        if (!endpoints || member >= members || logical_rank >= members) __builtin_trap();
        const auto relative = offset(reinterpret_cast<const void *>(reference), bytes);
        const auto &source = endpoints[logical_rank], &target = endpoints[member];
        if (target.extent < relative || bytes > target.extent - relative) __builtin_trap();
        const auto base = target.device_id == device_id ? target.sram : target.published;
        if (!base || relative > UINT64_MAX - base) __builtin_trap();
        if (writes)
            writes[member] = {target.sram,      target.extent,  relative,         base + relative, bytes,
                              source.device_id, source.core_id, target.device_id, target.core_id};
        return base + relative;
    }
    void complete_peer_write(unsigned producer, void *reference, uint64_t bytes) const {
        if (!endpoints || producer >= members || logical_rank >= members) __builtin_trap();
        const auto relative = offset(reference, bytes);
        const auto &source = endpoints[producer], &target = endpoints[logical_rank];
        const bool foreign = source.device_id != device_id;
        if (target.device_id != device_id || relative > target.extent || bytes > target.extent - relative)
            __builtin_trap();
        const auto base = foreign ? target.published : target.sram;
        if (!base || relative > UINT64_MAX - base) __builtin_trap();
        if (foreign) {
            copy_bytes(reference, reinterpret_cast<const void *>(base + relative), bytes);
            pipe_sync();
        }
        if (write_completions)
            write_completions[producer] = {target.sram,     target.extent,       relative,
                                           base + relative, foreign ? bytes : 0, source.device_id,
                                           source.core_id,  target.device_id,    target.core_id};
    }
    void finish_peer_writes() const { pipe_sync(); }
    bool is_local() const { return local_bases != nullptr; }
    bool has_barrier() const { return barrier != nullptr; }
    uint64_t offset(const void *address, uint64_t bytes = 0) const {
        const auto base = reinterpret_cast<uint64_t>(local);
        const auto value = reinterpret_cast<uint64_t>(address);
        if (value < base || value - base > extent || bytes > extent - (value - base)) __builtin_trap();
        return value - base;
    }
    uint64_t publish(const void *reference, uint64_t bytes) const {
        if (is_local()) return 0;
        if (!endpoints || logical_rank >= members) __builtin_trap();
        const auto &own = endpoints[logical_rank];
        const auto relative = offset(reference, bytes);
        if (own.device_id != device_id || relative > own.extent || bytes > own.extent - relative) __builtin_trap();
        if (!own.published) return 0;
        if (relative > UINT64_MAX - own.published) __builtin_trap();
        copy_bytes(reinterpret_cast<void *>(own.published + relative), reference, bytes);
        pipe_sync();
        return bytes;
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
inline uint64_t publish_rows(
    const Group &group, const void *reference, uint64_t rows, uint64_t row_bytes, uint64_t stride_bytes, unsigned pe,
    uint64_t block_bytes = 0
) {
    if (pe >= 4 || stride_bytes < row_bytes) __builtin_trap();
    uint64_t published = 0;
    auto *source = reinterpret_cast<const uint8_t *>(reference);
    for (uint64_t row = 0; row < rows; ++row) {
        if (block_bytes) {
            for (uint64_t column = block_bytes * pe; column < row_bytes; column += 4 * block_bytes) {
                const auto bytes = row_bytes - column < block_bytes ? row_bytes - column : block_bytes;
                published += group.publish(source + row * stride_bytes + column, bytes);
            }
        } else {
            const auto first = row_bytes * pe / 4, last = row_bytes * (pe + 1) / 4;
            published += group.publish(source + row * stride_bytes + first, last - first);
        }
    }
    return published;
}
inline uint64_t publish_rows_for_receivers(
    const Group &group, const void *reference, uint64_t rows, uint64_t row_bytes, uint64_t stride_bytes, unsigned pe,
    unsigned first_owner, unsigned owners_per_row, uint64_t chunk_bytes
) {
    if (pe >= 4 || !group.endpoints || !chunk_bytes || stride_bytes < row_bytes ||
        row_bytes != 4 * owners_per_row * chunk_bytes)
        __builtin_trap();
    const auto *source = reinterpret_cast<const uint8_t *>(reference);
    uint64_t published = 0;
    for (uint64_t row = 0; row < rows; ++row)
        for (unsigned chunk = 0; chunk < owners_per_row; ++chunk) {
            const auto owner = first_owner + row * owners_per_row + chunk;
            if (owner >= group.members) __builtin_trap();
            if (group.endpoints[owner].device_id == group.device_id) continue;
            if (!group.endpoints[group.rank()].published) __builtin_trap();
            published +=
                group.publish(source + row * stride_bytes + pe * (row_bytes / 4) + chunk * chunk_bytes, chunk_bytes);
        }
    return published;
}

}  // namespace peer

// Discontiguous bounded source regions.
namespace peer_regions {
struct Region {
    uint64_t source, published, extent, offset;
    uint32_t member, device, core, reserved;
};
struct Observation {
    peer::RouteObservation route;
    uint32_t region, member;
    uint64_t reads, measured_bytes;
};
static_assert(sizeof(Region) == 48 && offsetof(Region, member) == 32);
static_assert(std::is_trivially_copyable_v<Region> && std::is_standard_layout_v<Region>);
static_assert(sizeof(Observation) == 80 && offsetof(Observation, reads) == 64);
static_assert(std::is_trivially_copyable_v<Observation> && std::is_standard_layout_v<Observation>);
// Logical source-member coordinates are metadata. Every payload pointer is
// resolved against exactly one actual bounded source region before PTO use.
struct Group {
    uint8_t *local;
    unsigned logical_rank, members, region_count, device;
    const Region *regions;
    const wse::Group *barrier;
    Observation *observations;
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
        const auto base = region.device == device ? region.source : region.published;
        if (!base || offset - region.offset > UINT64_MAX - base) __builtin_trap();
        return base + offset - region.offset;
    }
    void observe_read(unsigned member, uint64_t offset, uint64_t bytes, unsigned pe) const {
        if (!bytes) return;
        if (pe >= 4 || !observations) __builtin_trap();
        const auto index = find(member, offset, bytes);
        const auto &region = regions[index];
        auto &observation = observations[pe * region_count + index];
        observation.route = {
            region.source,
            region.extent,
            offset - region.offset,
            segment_source(member, offset, bytes),
            bytes,
            region.device,
            region.core,
            device,
            unsigned(region.device != device)
        };
        observation.region = index;
        observation.member = member;
        observation.reads += 1;
        observation.measured_bytes += bytes;
    }
};
}  // namespace peer_regions
