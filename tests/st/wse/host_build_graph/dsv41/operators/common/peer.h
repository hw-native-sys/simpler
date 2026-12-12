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
#include <pto/pto-inst.hpp>
#include <wse/group.h>
#include <wse/pipe_sync.h>

namespace peer {
// The valid-column mask makes tails exact, including packed query records and headers.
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

// An ordered peer view, analogous to the source cooperative::Group address view.
// Local groups use admitted SRAM bases. Published groups use an opaque mirror per
// logical rank; Host completion, never this address object, orders their phases.
struct Group {
    uint8_t *local;
    uint8_t *published;
    uint64_t extent;
    uint64_t slot_bytes;
    unsigned logical_rank;
    unsigned members;
    const uint64_t *local_bases = nullptr;
    const wse::Group *barrier = nullptr;

    unsigned size() const { return members; }
    unsigned rank() const { return logical_rank; }
    void sync() const {
        // Reject an attempted cross-Device barrier instead of silently making it a no-op.
        if (!is_local() || !barrier) __builtin_trap();
        barrier->sync();
    }
    uint64_t peer_address(unsigned member, uint64_t reference, uint64_t bytes = 0) const {
        if (member >= members) __builtin_trap();
        const auto relative = offset(reinterpret_cast<const void *>(reference), bytes);
        if (is_local()) return local_bases[member] + relative;
        if (!published || !slot_bytes || slot_bytes < extent || member > (UINT64_MAX - relative) / slot_bytes)
            __builtin_trap();
        return reinterpret_cast<uint64_t>(published) + member * slot_bytes + relative;
    }
    bool is_local() const { return local_bases != nullptr; }
    uint64_t offset(const void *address, uint64_t bytes = 0) const {
        const auto base = reinterpret_cast<uint64_t>(local);
        const auto value = reinterpret_cast<uint64_t>(address);
        if (value < base || value - base > extent || bytes > extent - (value - base)) __builtin_trap();
        return value - base;
    }
    void publish(const void *reference, uint64_t bytes) const {
        if (is_local()) return;
        const auto address = peer_address(logical_rank, reinterpret_cast<uint64_t>(reference), bytes);
        copy_bytes(reinterpret_cast<void *>(address), reference, bytes);
        pipe_sync();
    }
    void publish_striped(const void *reference, uint64_t bytes, unsigned pe, unsigned pes = 4) const {
        if (!pes || pe >= pes) __builtin_trap();
        const auto first = bytes * pe / pes, last = bytes * (pe + 1) / pes;
        publish(reinterpret_cast<const uint8_t *>(reference) + first, last - first);
    }
    uint64_t result_address(const void *reference, uint64_t bytes = 0) const {
        if (is_local() || !published || !slot_bytes || slot_bytes < extent) __builtin_trap();
        const auto relative = offset(reference, bytes);
        if (members > (UINT64_MAX - relative) / slot_bytes) __builtin_trap();
        return reinterpret_cast<uint64_t>(published) + members * slot_bytes + relative;
    }
};
// A producer's writable argument covers its own slot; consumers bind the group view.
inline Group published_group(
    uint8_t *local, uint8_t *own_publication, uint64_t extent, uint64_t slot_bytes, unsigned rank, unsigned members
) {
    const auto address = reinterpret_cast<uint64_t>(own_publication);
    if (!slot_bytes || slot_bytes < extent || rank >= members || rank > address / slot_bytes) __builtin_trap();
    return {local,  reinterpret_cast<uint8_t *>(address - uint64_t(rank) * slot_bytes), extent, slot_bytes, rank,
            members};
}
// Publish only the rows/columns produced by the invoking PE. A nonzero block
// size retains cyclic N-block ownership; zero selects consecutive column stripes.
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
}  // namespace peer
