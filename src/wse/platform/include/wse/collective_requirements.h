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
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace wse {
// At notify_offset, reserve N DMA arrival words followed by N receiver-owned
// cumulative targets. Initialize both arrays to zero before the first send.
constexpr uint64_t collective_counter_bytes(uint32_t count) { return 2ull * sizeof(uint32_t) * count; }

// Byte offsets within each group rank's application SRAM window.
struct CollectiveBuffer {
    uint32_t src_offset, src_bytes, dst_offset, dst_bytes;
    uint32_t scratch_offset, scratch_bytes, notify_offset, counter_count;
};

struct DmaBlock {
    uint32_t src_offset, dst_offset, bytes;
};
template <std::size_t N>
using DmaLayout = std::array<DmaBlock, N>;

// Per-rank auxiliary storage. Alignment is sufficient for all region starts,
// including the uint32_t notification counters. Payload sizes are in bytes.
struct CollectiveRequirements {
    uint32_t scratch_bytes;
    uint32_t counter_count;
    uint32_t alignment;
};

// A uniform frame shared by all ranks must cover the largest demand for each resource.
template <class Query>
constexpr CollectiveRequirements uniform_requirements(uint32_t ranks, uint32_t bytes, Query query) {
    auto result = query(ranks, 0, bytes);
    for (uint32_t rank = 1; rank < ranks; ++rank) {
        const auto req = query(ranks, rank, bytes);
        result.scratch_bytes = std::max(result.scratch_bytes, req.scratch_bytes);
        result.counter_count = std::max(result.counter_count, req.counter_count);
        result.alignment = std::max(result.alignment, req.alignment);
    }
    return result;
}

namespace detail {
constexpr bool overlaps(uint64_t a, uint64_t n, uint64_t b, uint64_t m) { return n && m && a < b + m && b < a + n; }
constexpr bool valid_buffers(CollectiveBuffer b, uint64_t limit, bool sparse) {
    const uint64_t offsets[] = {b.src_offset, b.dst_offset, b.scratch_offset, b.notify_offset};
    const uint64_t sizes[] = {b.src_bytes, b.dst_bytes, b.scratch_bytes, collective_counter_bytes(b.counter_count)};
    if (b.notify_offset % 4) return false;
    for (unsigned i = 0; i < 4; ++i) {
        if (offsets[i] + sizes[i] > limit) return false;
        if (sparse && i == 1) continue;  // Check actual source and destination blocks below.
        for (unsigned j = 0; j < i; ++j)
            if (overlaps(offsets[i], sizes[i], offsets[j], sizes[j])) return false;
    }
    return true;
}

constexpr unsigned levels(uint32_t n) {
    unsigned k = 0;
    while ((2ull << k) <= n)
        ++k;
    return k;
}
constexpr uint32_t subtree(uint32_t r, uint32_t n) { return r ? std::min(r & (0u - r), n - r) : n; }
constexpr unsigned children(uint32_t r, uint32_t n) {
    const auto length = subtree(r, n);
    return length == 1 ? 0 : levels(length - 1) + 1;
}
// Pair adjacent ranks below the next smaller power of two.
constexpr uint32_t boundary(uint32_t lane, uint32_t extra) { return lane + std::min(lane, extra); }
constexpr uint64_t rs_blocks(uint32_t n, uint32_t lane, unsigned steps) {
    const auto active = 1u << levels(n), extra = n - active;
    uint64_t blocks = n;
    for (unsigned k = 0; k < steps; ++k) {
        auto bit = active >> (k + 1), first = lane & ~(bit - 1);
        blocks += boundary(first + bit, extra) - boundary(first, extra);
    }
    return blocks;
}

constexpr void check_payload(uint32_t n, uint32_t rank, uint32_t bytes, bool per_rank = false) {
    if (rank >= n || !bytes || (per_rank && bytes > UINT32_MAX / n))
        throw std::invalid_argument("Invalid collective group, rank or payload size");
}

template <class T = uint8_t>
constexpr CollectiveRequirements storage(uint64_t scratch, uint32_t counters) {
    static_assert(std::is_arithmetic_v<T>);
    if (scratch > UINT32_MAX) throw std::overflow_error("Collective scratch exceeds the buffer size field");
    return {static_cast<uint32_t>(scratch), counters, std::max(alignof(T), alignof(uint32_t))};
}

constexpr uint64_t relay_bytes(uint32_t n, uint32_t rank, uint32_t bytes) {
    const auto blocks = subtree(rank, n);
    return rank && blocks > 1 ? uint64_t(blocks) * bytes : 0;
}

// Shared by the query and the execution path, which also needs each stage offset.
template <class T, class Record>
constexpr uint64_t allreduce_slices(unsigned steps, uint32_t bytes, Record record) {
    uint64_t elements = bytes / sizeof(T), total = 0;
    for (unsigned k = 0; k < steps; ++k) {
        record(k, total);
        elements = (elements + 1) / 2;
        total += elements * sizeof(T);
    }
    return total;
}

template <class T>
constexpr CollectiveRequirements allreduce_storage(uint32_t n, uint32_t rank, uint32_t bytes, uint64_t slices) {
    const auto steps = levels(n), active = 1u << steps;
    if (rank >= active) return storage<T>(0, 1);
    const bool paired = rank < n - active;
    return storage<T>(slices + (paired ? bytes : 0), 2 * steps + paired);
}

template <std::size_t N, class BlockAt>
constexpr CollectiveRequirements direct_storage(uint32_t rank, BlockAt block) {
    if (rank >= N) throw std::invalid_argument("Invalid collective rank");
    for (std::size_t s = 0; s < N; ++s)
        if (s != rank && block(s).bytes) return storage(0, 1);
    return storage(0, 0);
}
}  // namespace detail

constexpr CollectiveRequirements broadcast_requirements(uint32_t n, uint32_t rank, uint32_t bytes) {
    detail::check_payload(n, rank, bytes);
    return detail::storage(0, rank != 0);
}

constexpr CollectiveRequirements scatter_requirements(uint32_t n, uint32_t rank, uint32_t bytes) {
    detail::check_payload(n, rank, bytes, true);
    return detail::storage(detail::relay_bytes(n, rank, bytes), rank != 0);
}

constexpr CollectiveRequirements gather_requirements(uint32_t n, uint32_t rank, uint32_t bytes) {
    detail::check_payload(n, rank, bytes, true);
    return detail::storage(detail::relay_bytes(n, rank, bytes), detail::children(rank, n));
}

template <class T = float>
constexpr CollectiveRequirements reduce_requirements(uint32_t n, uint32_t rank, uint32_t bytes) {
    detail::check_payload(n, rank, bytes);
    if (bytes % sizeof(T)) throw std::invalid_argument("Reduction requires whole elements");
    const auto children = detail::children(rank, n);
    return detail::storage<T>((children + 1ull) * bytes, children);
}

constexpr CollectiveRequirements allgather_requirements(uint32_t n, uint32_t rank, uint32_t bytes) {
    detail::check_payload(n, rank, bytes, true);
    const auto steps = detail::levels(n), extra = n - (1u << steps);
    if (rank < 2 * extra && (rank & 1)) return detail::storage(0, 1);
    return detail::storage(0, steps + (rank < 2 * extra));
}

template <class T = float>
constexpr CollectiveRequirements reduce_scatter_requirements(uint32_t n, uint32_t rank, uint32_t bytes) {
    const auto counters = allgather_requirements(n, rank, bytes).counter_count;
    if (bytes % sizeof(T)) throw std::invalid_argument("Reduction requires whole elements");
    const auto steps = detail::levels(n), extra = n - (1u << steps);
    if (rank < 2 * extra && (rank & 1)) return detail::storage<T>(0, counters);
    const auto lane = rank < 2 * extra ? rank / 2 : rank - extra;
    const auto blocks = detail::rs_blocks(n, lane, steps) + (lane < extra ? n : 0);
    return detail::storage<T>(blocks * bytes, counters);
}

template <class T = float>
constexpr CollectiveRequirements allreduce_requirements(uint32_t n, uint32_t rank, uint32_t bytes) {
    detail::check_payload(n, rank, bytes);
    if (bytes % sizeof(T)) throw std::invalid_argument("Reduction requires whole elements");
    const auto slices = detail::allreduce_slices<T>(detail::levels(n), bytes, [](unsigned, uint64_t) {});
    return detail::allreduce_storage<T>(n, rank, bytes, slices);
}

constexpr CollectiveRequirements alltoall_requirements(uint32_t n, uint32_t rank, uint32_t bytes) {
    detail::check_payload(n, rank, bytes, true);
    return detail::storage(0, n > 1);
}

template <std::size_t N>
constexpr CollectiveRequirements allgatherv_requirements(uint32_t rank, const DmaLayout<N> &blocks) {
    return detail::direct_storage<N>(rank, [&](std::size_t s) {
        return blocks[s];
    });
}

// All offsets are bytes from the respective Core's application SRAM base.
struct AllToAllVSend {
    uint32_t dst_rank, src_offset, dst_offset, bytes, notify_offset;
};
struct AllToAllVReceive {
    uint32_t notify_offset, remote_bytes;
};

constexpr CollectiveRequirements alltoallv_requirements(uint64_t remote_bytes) {
    if (remote_bytes > UINT32_MAX) throw std::overflow_error("AllToAllV receive threshold overflow");
    return detail::storage(0, remote_bytes != 0);
}
}  // namespace wse
