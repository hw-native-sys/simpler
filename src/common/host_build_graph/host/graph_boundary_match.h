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

#include <string.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>
#include <type_traits>
#include <vector>

#include "host_build_graph/host/tensormap.h"
#include "host_build_graph/types.h"

// What a recorded Graph boundary is compared against when a later submission presents the
// same key. Nothing here logs or reaches orchestrator state: every function is a predicate
// over a recorded boundary and a candidate argument list, which is what lets the reuse
// decision be tested on its own.

// One boundary tensor parameter reduced to what a later invocation is checked against.
//
// The match path reads every parameter on every same-key submission, and a parameter's own
// form is a 128-byte simpler::hbg::Tensor whose compared fields straddle both of its cache
// lines. Here one parameter's comparison is one cache line, and a boundary is a contiguous
// run of them carrying only what the comparison reads.
//
// Each field keeps the type it is compared against, so a comparison is a comparison rather
// than a cast.
//
// start_offset is here but is not compared directly: an argument may slide between
// invocations, and what is pinned is its offset from its alias partition's representative
// (see graph_boundary_arrangement_matches), which needs both this and the representative's.
struct GraphBoundaryTensorMatch {
    uint64_t buffer_size;
    uint64_t start_offset;
    uint32_t shapes[MAX_TENSOR_DIMS];
    uint32_t strides[MAX_TENSOR_DIMS];
    // The lowest-numbered parameter sharing this one's buffer, itself when none earlier
    // does. A relation between parameters rather than a property of one, carried here so
    // the arrangement check reads it from the same line as the offset it pairs with.
    uint16_t alias_rep;
    uint8_t ndims;
    DataType dtype;
    bool manual_dep;
    bool is_contiguous;
    TensorArgType tag;
};
static_assert(sizeof(GraphBoundaryTensorMatch) == 64, "one parameter's comparison must stay one cache line");

// Everything a later submission on one Graph key is checked against.
//
// Only the tensors. A boundary scalar is refreshed on every replay -- the Graph's
// scalar source refs index this boundary and the outer task's payload carries that
// invocation's values -- so what one held at record time binds nothing and comparing it
// would refuse a Graph that is still valid. A Graph's fixed values are in its Config,
// which is compared where it is submitted.
struct GraphBoundaryMatchInfo {
    std::vector<GraphBoundaryTensorMatch> tensors;
};

inline GraphBoundaryTensorMatch graph_boundary_tensor_match_of(const simpler::hbg::Tensor &tensor, TensorArgType tag) {
    GraphBoundaryTensorMatch match{};
    match.buffer_size = tensor.buffer.size;
    match.start_offset = tensor.start_offset;
    // Only the dimensions in use, which is also the range graph_boundary_tensor_matches
    // compares: a value-initialized record then holds zero past ndims rather than
    // whatever the argument's unused slots happened to carry.
    std::copy(std::begin(tensor.shapes), std::begin(tensor.shapes) + tensor.ndims, std::begin(match.shapes));
    std::copy(std::begin(tensor.strides), std::begin(tensor.strides) + tensor.ndims, std::begin(match.strides));
    match.ndims = static_cast<uint8_t>(tensor.ndims);
    match.tag = tag;
    match.dtype = tensor.dtype;
    match.manual_dep = tensor.manual_dep;
    match.is_contiguous = tensor.is_contiguous;
    return match;
}

// Settle the alias partition of a boundary's parameters: which of them share a buffer.
// Fills `rep_out[i]` with the lowest-numbered parameter sharing parameter i's buffer --
// itself when no earlier one does -- which names the partition uniquely, so two boundaries
// form the same partition exactly when their rep arrays are equal.
//
// Grouping is by buffer address alone, so the answer needs no ordering: each parameter's
// representative is the first parameter that reached its address, and argument order is
// the scan order, so "first to arrive" is "lowest-numbered" for free. There are two
// implementations of that one contract below -- a hash and a sort -- and they agree on
// `rep_out` for every boundary either accepts.
//
// That two parameters over *different* addresses name non-overlapping memory is a
// precondition here, not something either checks. Every buffer a boundary can name comes
// from the one allocator, which hands out disjoint blocks. Proving it instead would need
// the addresses in order, and a sort cannot be narrowed to the pairs at risk because any
// pair may be the overlapping one.
//
// Two refusals remain, and both are answerable from one address's own group:
//   - an empty buffer, which holds no tensor and whose zero-width window would share an
//     address with the parameter after it;
//   - one address carrying two sizes, which contradicts what a parameter's recording-space
//     window is: graph_capture_boundary reserves one window per address and sizes
//     it from the representative, so the group has to agree on how wide that is.
//
// Any edit to one of the two must land in the other: a boundary they disagree about would
// be accepted or refused depending on how much probing it happened to cost.
inline bool graph_alias_partition_sorted(const GraphTaskArgs &args, uint16_t *rep_out) {
    const int32_t count = args.tensor_count();
    std::array<int32_t, GRAPH_MAX_TENSOR_ARGS> order{};
    for (int32_t i = 0; i < count; ++i) {
        order[i] = i;
    }
    // Address, then argument index to make the order total -- so equal addresses come out
    // in argument order and a run's first entry is its representative.
    std::sort(order.begin(), order.begin() + count, [&args](int32_t lhs, int32_t rhs) {
        const uint64_t a = args.tensor(lhs).ref().buffer.addr;
        const uint64_t b = args.tensor(rhs).ref().buffer.addr;
        if (a != b) return a < b;
        return lhs < rhs;
    });

    for (int32_t k = 0; k < count;) {
        const int32_t rep = order[k];
        const uint64_t addr = args.tensor(rep).ref().buffer.addr;
        const uint64_t size = args.tensor(rep).ref().buffer.size;
        if (size == 0) return false;
        for (; k < count; ++k) {
            const int32_t member = order[k];
            if (args.tensor(member).ref().buffer.addr != addr) break;
            if (args.tensor(member).ref().buffer.size != size) return false;
            rep_out[member] = static_cast<uint16_t>(rep);
        }
    }
    return true;
}

inline bool graph_alias_partition(const GraphTaskArgs &args, uint16_t *rep_out) {
    // A slot holds a parameter index, not a key, so the table is one byte per slot and
    // clearing it is a single small memset. The keys stay in the parameters themselves: a
    // probe re-reads one, and that read costs nothing the pass did not already pay, since
    // the compare lands on the same simpler::hbg::Tensor cache line as the buffer.size
    // test above. At half load a parameter takes barely more than one probe.
    static_assert(GRAPH_MAX_TENSOR_ARGS < 0xFF, "a parameter index must fit the slot byte");
    constexpr uint32_t SLOT_BITS = 8;
    constexpr size_t SLOT_COUNT = size_t{1} << SLOT_BITS;
    static_assert(
        SLOT_COUNT >= 2 * size_t{GRAPH_MAX_TENSOR_ARGS}, "the table must stay under half full at the boundary cap"
    );
    constexpr uint8_t SLOT_EMPTY = 0xFF;
    // Probes this may spend before conceding to the sort, per parameter. Linear probing is
    // quadratic once the addresses cluster onto one slot, and the table's half-load bound
    // caps the average probe count but not that tail; conceding is what keeps an
    // O(n log n) ceiling under the routine as a whole.
    //
    // Half load costs about 1.5 probes per parameter, so four leaves room for ordinary
    // clustering while staying far below what a degenerate boundary spends. A concession
    // costs one sort, which bounds what an over-tight budget can cost.
    constexpr int32_t MAX_PROBES_PER_PARAM = 4;

    const int32_t count = args.tensor_count();
    std::array<uint8_t, SLOT_COUNT> slots;
    memset(slots.data(), SLOT_EMPTY, slots.size());
    int32_t probes_left = count * MAX_PROBES_PER_PARAM;

    for (int32_t i = 0; i < count; ++i) {
        const PTOBufferHandle &buffer = args.tensor(i).ref().buffer;
        if (buffer.size == 0) return false;
        size_t slot = addr_to_slot(buffer.addr, SLOT_BITS);
        while (true) {
            // The sort rewrites every entry of rep_out, so the entries this pass already
            // settled are replaced rather than mixed with.
            if (--probes_left < 0) return graph_alias_partition_sorted(args, rep_out);
            const uint8_t occupant = slots[slot];
            if (occupant == SLOT_EMPTY) {
                slots[slot] = static_cast<uint8_t>(i);
                rep_out[i] = static_cast<uint16_t>(i);
                break;
            }
            const PTOBufferHandle &held = args.tensor(occupant).ref().buffer;
            if (held.addr == buffer.addr) {
                if (held.size != buffer.size) return false;
                rep_out[i] = static_cast<uint16_t>(occupant);
                break;
            }
            slot = (slot + 1) & (SLOT_COUNT - 1);
        }
    }
    return true;
}

// TensorData and the compact record keep the same four adjacent bytes. Read
// them without imposing alignment on the record or comparing any padding.
template <typename T>
inline uint32_t graph_boundary_tensor_flags(const T &tensor) {
    constexpr size_t offset = offsetof(T, ndims);
    static_assert(std::is_standard_layout_v<T> && std::has_unique_object_representations_v<bool>);
    static_assert(
        offsetof(T, dtype) == offset + 1 && offsetof(T, manual_dep) == offset + 2 &&
        offsetof(T, is_contiguous) == offset + 3 && sizeof(bool) == 1
    );
    uint32_t flags;
    memcpy(&flags, reinterpret_cast<const unsigned char *>(&tensor) + offset, sizeof(flags));
    return flags;
}

// Whether one boundary tensor parameter is presented again as it was recorded.
//
// Deliberately not compared: `buffer.addr` and `owner_task_id`, which a captured parameter
// carries in the recording's own terms rather than the caller's; `version` and
// `address_space`, which the contract lets vary; `extent_elem_cache`, which shapes and
// strides already settle; and start_offset, which an argument may slide between
// invocations -- what may not change is its offset *within its alias partition*, which
// graph_boundary_arrangement_matches checks for the boundary as a whole.
inline bool graph_boundary_tensor_matches(
    const GraphBoundaryTensorMatch &expected, const simpler::hbg::Tensor &actual, TensorArgType actual_tag
) {
    if (actual.buffer.size != expected.buffer_size || actual_tag != expected.tag ||
        graph_boundary_tensor_flags(actual) != graph_boundary_tensor_flags(expected))
        return false;
    // Compare adjacent axes in pairs. Never read the unused axis after an odd rank.
    uint32_t d = 0;
    for (; d + 1 < actual.ndims; d += 2) {
        if (memcmp(actual.shapes + d, expected.shapes + d, 2 * sizeof(uint32_t)) != 0 ||
            memcmp(actual.strides + d, expected.strides + d, 2 * sizeof(uint32_t)) != 0)
            return false;
    }
    return d == actual.ndims || (actual.shapes[d] == expected.shapes[d] && actual.strides[d] == expected.strides[d]);
}

// Whether `args` presents the alias partition the recording was captured with, and each
// parameter at the same offset within its partition.
//
// Two things are checked together because they are one property. A partition's members
// share a buffer, and the body's WAR/WAW edges were inferred from where their views sat
// in it; those edges are fixed in the Graph, so the arrangement has to come back.
// What may change is where the partition as a whole sits: every recorded tensor is rebuilt
// against the origin of the parameter it came from, so a uniform slide moves them all with
// it and the distances survive. A differential slide does not, which is what the offset
// comparison refuses.
//
// The partition is compared as the whole rep array rather than parameter by parameter: an
// array names its partition uniquely, so equality catches a class that split and a class
// that merged alike, and one parameter's rep on its own answers neither.
inline bool graph_boundary_arrangement_matches(const GraphBoundaryTensorMatch *recorded, const GraphTaskArgs &args) {
    std::array<uint16_t, GRAPH_MAX_TENSOR_ARGS> actual_rep{};
    if (!graph_alias_partition(args, actual_rep.data())) return false;
    for (int32_t i = 0; i < args.tensor_count(); ++i) {
        if (actual_rep[i] != recorded[i].alias_rep) return false;
        // Signed, because a partition's representative is its lowest-numbered member
        // rather than its lowest-addressed one, so a member may sit before it.
        const int32_t rep = recorded[i].alias_rep;
        if (rep == i) continue;
        const int64_t actual_delta = static_cast<int64_t>(args.tensor(i).ref().start_offset) -
                                     static_cast<int64_t>(args.tensor(rep).ref().start_offset);
        const int64_t recorded_delta =
            static_cast<int64_t>(recorded[i].start_offset) - static_cast<int64_t>(recorded[rep].start_offset);
        if (actual_delta != recorded_delta) return false;
    }
    return true;
}
