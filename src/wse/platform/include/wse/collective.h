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
#include "wse/collective_requirements.h"
#include "wse/dma.h"
#include "wse/group.h"
#include <algorithm>
#include <array>
#include <pto/pto-inst.hpp>
#include <type_traits>

namespace wse {

enum class ReduceOp { SUM, MAX, MIN };
// Logical rank order within a registered PE group. The Host supplies the
// parent rank of each participant. No additional barrier or Group ID is needed.
template <size_t N>
struct GroupRanks {
    Group parent;
    const std::array<uint32_t, N> &indices;
    uint32_t first = 0;
    constexpr uint32_t size() const { return N; }
    uint32_t rank() const {
        const auto me = parent.rank();
        for (uint32_t i = 0; i < N; ++i)
            if (first + uint64_t(indices[i]) == me) return i;
        throw std::invalid_argument("Caller missing from collective ranks");
    }
    GroupEndpoint member(uint32_t i) const {
        if (i >= N || first + uint64_t(indices[i]) >= parent.size())
            throw std::invalid_argument("Invalid collective rank mapping");
        return parent.member(first + indices[i]);
    }
};

namespace detail {
template <class B>
inline constexpr uint32_t ranks = std::extent_v<B>;
template <size_t N>
inline constexpr uint32_t ranks<std::array<CollectiveBuffer, N>> = N;

template <class G>
inline const SramAllocation &rank_window(const int64_t *args, const G &group, uint32_t rank) {
    if (rank >= group.size()) throw std::invalid_argument("Invalid collective rank");
    const auto endpoint = group.member(rank);
    const auto *global = reinterpret_cast<const GlobalContext *>(args[SPMD_GLOBAL_CONTEXT_INDEX]);
    const auto &access = *reinterpret_cast<const SramAccess *>(global->sram_base + global->sram_access_offset);
    const auto *windows = reinterpret_cast<const SramAllocation *>(global->sram_base + access.allocations_offset);
    const SramAllocation *window = nullptr;
    for (uint32_t i = 0; i < access.allocation_count; ++i) {
        if (windows[i].device_id != endpoint.device_id ||
            windows[i].owner % access.cores_per_device != endpoint.core_id)
            continue;
        if (window) throw std::invalid_argument("Collective requires one SRAM window per core");
        window = windows + i;
    }
    if (!window) throw std::out_of_range("Missing application SRAM");
    return *window;
}

// Validate every participant before issuing any write, including remote scratch and counters.
template <class B, class G>
inline auto validate_windows(const int64_t *args, const G &group, const B &buffers, bool sparse = false) {
    const auto &port = dma_port(args);
    if (port.has_tickets(port.engine, get_pe_id()))
        throw std::invalid_argument("Consume all DMA tickets on this PE before entering a collective");
    constexpr auto count = ranks<B>;
    static_assert(count > 0, "Expected a fixed-size CollectiveBuffer table");
    std::array<uint64_t, count> base{};
    if (group.size() != count || group.rank() >= count)
        throw std::invalid_argument("Collective group size or rank mismatch");
    for (uint32_t r = 0; r < count; ++r) {
        const auto *window = &rank_window(args, group, r);
        if (!detail::valid_buffers(buffers[r], window->bytes, sparse))
            throw std::out_of_range("Collective exceeds application SRAM");
        base[r] = window->base;
        for (uint32_t i = 0; i < r; ++i)
            if (base[i] == base[r]) throw std::invalid_argument("Collective needs distinct cores");
    }

    return base;
}

inline void require_capacity(bool ok) {
    if (!ok) throw std::invalid_argument("Invalid WSE collective size, capacity or counter count");
}
inline void require_storage(const CollectiveBuffer &b, CollectiveRequirements req) {
    require_capacity(b.scratch_bytes >= req.scratch_bytes && b.counter_count >= req.counter_count);
}
// The validated counter region contains arrival words followed by receiver-owned
// targets. Early arrivals count toward this round, so advance from the saved target.
inline DmaSubscription subscribe_next(const int64_t *args, uint64_t address, uint64_t bytes, uint32_t counter_count) {
    auto &expect_cnt = reinterpret_cast<uint32_t *>(address)[counter_count];
    if (bytes > UINT32_MAX - expect_cnt) throw std::out_of_range("WSE collective cumulative byte count overflow");
    const auto next = expect_cnt + static_cast<uint32_t>(bytes);
    auto sub = wse::dma_subscribe(args, address, next);
    expect_cnt = next;
    return sub;
}

// Check each Core's reads against its writes, including the local copy.
// Multiple destinations may read the same input. Empty blocks have no footprint.
template <class B, class BlockAt>
inline uint64_t validate_blocks(const B &buffers, uint32_t rank, BlockAt block) {
    constexpr auto n = ranks<B>;
    uint64_t expected = 0;
    for (uint32_t d = 0; d < n; ++d) {
        const auto &local = buffers[d];
        require_storage(local, direct_storage<n>(d, [&](uint32_t s) {
                            return block(s, d);
                        }));
        for (uint32_t s = 0; s < n; ++s) {
            const auto &a = block(s, d);
            if (!a.bytes) continue;
            require_capacity(
                uint64_t(a.src_offset) + a.bytes <= buffers[s].src_bytes &&
                uint64_t(a.dst_offset) + a.bytes <= local.dst_bytes
            );
            const auto dst = uint64_t(local.dst_offset) + a.dst_offset;
            for (uint32_t i = 0; i < n; ++i) {
                const auto &read = block(d, i);
                require_capacity(!overlaps(dst, a.bytes, uint64_t(local.src_offset) + read.src_offset, read.bytes));
                if (i < s) {
                    const auto &prior = block(i, d);
                    require_capacity(!overlaps(a.dst_offset, a.bytes, prior.dst_offset, prior.bytes));
                }
            }
            if (d == rank && s != d) expected += a.bytes;
        }
    }
    return expected;
}
template <class T, class B>
inline void validate_reduction(const B &buffers, uint32_t bytes, ReduceOp op) {
    static_assert(std::is_arithmetic_v<T>);
    require_capacity(bytes && bytes % sizeof(T) == 0);
    if (op != ReduceOp::SUM && op != ReduceOp::MAX && op != ReduceOp::MIN)
        throw std::invalid_argument("Unsupported WSE reduction");
    for (const auto &b : buffers)
        require_capacity((b.src_offset | b.dst_offset | b.scratch_offset) % alignof(T) == 0);
}

// Only local SRAM ranges reach these TileOps. Limit the final tile to the
// valid lanes so a short slice cannot touch another in-flight DMA range.
inline void tile_copy(uint64_t dst, uint64_t src, uint64_t bytes) {
    constexpr unsigned cols = 128;
    using Row = pto::global_tensor<uint8_t, pto::RowMajor<1, cols>>;
    for (uint64_t off = 0; off < bytes; off += cols) {
        const auto count = std::min<uint64_t>(cols, bytes - off);
        pto::VecTileM16<uint8_t, 1, cols, 1, pto::DYNAMIC> value(count);
        Row from(reinterpret_cast<uint8_t *>(src + off)), to(reinterpret_cast<uint8_t *>(dst + off));
        pto::TLOAD(value, from);
        pto::TSTORE(to, value);
    }
}

template <class T>
inline void tile_reduce(uint64_t dst, uint64_t src, uint64_t bytes, ReduceOp op) {
    // M32 supports 64-bit lanes as well as FP32. Mask rows for short slices.
    constexpr unsigned rows = 32;
    using Column = pto::global_tensor<T, pto::RowMajor<rows, 1>>;
    using Tile = pto::VecTileM32<T, rows, 1, pto::DYNAMIC, 1>;
    for (uint64_t off = 0; off < bytes; off += rows * sizeof(T)) {
        const auto count = std::min<uint64_t>(rows, (bytes - off) / sizeof(T));
        Column acc(reinterpret_cast<T *>(dst + off)), incoming(reinterpret_cast<T *>(src + off));
        Tile a(count), b(count), result(count);
        pto::TLOAD(a, acc);
        pto::TLOAD(b, incoming);
        if (op == ReduceOp::SUM) pto::TADD(result, a, b);
        else if (op == ReduceOp::MAX) pto::TMAX(result, a, b);
        else pto::TMIN(result, a, b);
        pto::TSTORE(acc, result);
    }
}
}  // namespace detail

template <class B>
inline void broadcast(const int64_t *args, const Group &group, const B &buffers, uint32_t payload_bytes) {
    constexpr auto n = detail::ranks<B>;
    const auto base = detail::validate_windows(args, group, buffers);
    const auto rank = group.rank();
    const auto &local = buffers[rank];
    const uint64_t width = payload_bytes;
    detail::require_capacity(width);
    for (uint32_t r = 0; r < n; ++r) {
        const auto &b = buffers[r];
        detail::require_capacity((r || b.src_bytes >= width) && b.dst_bytes >= width);
        detail::require_storage(b, broadcast_requirements(n, r, payload_bytes));
    }

    const auto children = detail::children(rank, n);
    if (rank)
        dma_wait_notify(
            args, detail::subscribe_next(args, base[rank] + local.notify_offset, width, local.counter_count)
        );
    const auto data = base[rank] + local.dst_offset;
    if (!rank) detail::tile_copy(data, base[rank] + local.src_offset, width);
    for (unsigned k = children; k-- > 0;) {
        const auto peer = rank ^ (1u << k);
        auto ticket = dma_submit(
            args, {base[peer] + buffers[peer].dst_offset, data, 1, width, width, width,
                   base[peer] + buffers[peer].notify_offset}
        );
        dma_wait_source(args, ticket);
    }
}

template <class B>
inline void scatter(const int64_t *args, const Group &group, const B &buffers, uint32_t payload_bytes) {
    constexpr auto n = detail::ranks<B>;
    const auto base = detail::validate_windows(args, group, buffers);
    const auto rank = group.rank();
    const auto &local = buffers[rank];
    const uint64_t width = payload_bytes;
    detail::require_capacity(width && width <= UINT32_MAX / n);
    for (uint32_t r = 0; r < n; ++r) {
        const auto &b = buffers[r];
        detail::require_capacity((r || b.src_bytes >= n * width) && b.dst_bytes >= width);
        detail::require_storage(b, scatter_requirements(n, r, payload_bytes));
    }

    const auto children = detail::children(rank, n);
    if (rank)
        dma_wait_notify(
            args, detail::subscribe_next(
                      args, base[rank] + local.notify_offset, width * detail::subtree(rank, n), local.counter_count
                  )
        );
    const auto data = base[rank] + (!rank ? local.src_offset : children ? local.scratch_offset : local.dst_offset);
    if (!rank || children) detail::tile_copy(base[rank] + local.dst_offset, data, width);
    for (unsigned k = children; k-- > 0;) {
        const auto peer = rank ^ (1u << k);
        const auto blocks = detail::subtree(peer, n);
        const auto bytes = blocks * width;
        const auto to = base[peer] + (blocks > 1 ? buffers[peer].scratch_offset : buffers[peer].dst_offset);
        auto ticket = dma_submit(
            args, {to, data + (peer - rank) * width, 1, bytes, bytes, bytes, base[peer] + buffers[peer].notify_offset}
        );
        dma_wait_source(args, ticket);
    }
}

template <class B>
inline void gather(const int64_t *args, const Group &group, const B &buffers, uint32_t payload_bytes) {
    constexpr auto n = detail::ranks<B>;
    const auto base = detail::validate_windows(args, group, buffers);
    const auto rank = group.rank();
    const auto &local = buffers[rank];
    const uint64_t width = payload_bytes;
    detail::require_capacity(width && width <= UINT32_MAX / n);
    for (uint32_t r = 0; r < n; ++r) {
        const auto &b = buffers[r];
        detail::require_capacity(b.src_bytes >= width && (r || b.dst_bytes >= n * width));
        detail::require_storage(b, gather_requirements(n, r, payload_bytes));
    }

    const auto children = detail::children(rank, n);
    const auto data = base[rank] + (!rank ? local.dst_offset : children ? local.scratch_offset : local.src_offset);
    if (!rank || children) detail::tile_copy(data, base[rank] + local.src_offset, width);
    for (unsigned k = 0; k < children; ++k) {
        dma_wait_notify(
            args, detail::subscribe_next(
                      args, base[rank] + local.notify_offset + 4ull * k, width * detail::subtree(rank ^ (1u << k), n),
                      local.counter_count
                  )
        );
    }
    if (rank) {
        const auto bit = rank & (0u - rank), peer = rank ^ bit;
        const auto k = detail::levels(bit);
        const auto to = base[peer] + (peer ? buffers[peer].scratch_offset : buffers[peer].dst_offset) + bit * width;
        const auto bytes = width * detail::subtree(rank, n);
        auto ticket =
            dma_submit(args, {to, data, 1, bytes, bytes, bytes, base[peer] + buffers[peer].notify_offset + 4ull * k});
        dma_wait_source(args, ticket);
    }
}

template <class T = float, class B>
inline void reduce(const int64_t *args, const Group &group, const B &buffers, uint32_t payload_bytes, ReduceOp op) {
    constexpr auto n = detail::ranks<B>;
    const auto base = detail::validate_windows(args, group, buffers);
    const auto rank = group.rank();
    const auto &local = buffers[rank];
    const uint64_t width = payload_bytes;
    detail::validate_reduction<T>(buffers, payload_bytes, op);
    for (uint32_t r = 0; r < n; ++r) {
        const auto &b = buffers[r];
        detail::require_capacity(b.src_bytes >= width && (r || b.dst_bytes >= width));
        detail::require_storage(b, reduce_requirements<T>(n, r, payload_bytes));
    }

    const auto children = detail::children(rank, n);
    const auto data = base[rank] + local.scratch_offset + children * width;
    detail::tile_copy(data, base[rank] + local.src_offset, width);
    for (unsigned k = 0; k < children; ++k) {
        dma_wait_notify(
            args, detail::subscribe_next(args, base[rank] + local.notify_offset + 4ull * k, width, local.counter_count)
        );
        detail::tile_reduce<T>(data, base[rank] + local.scratch_offset + k * width, width, op);
    }
    if (rank) {
        const auto bit = rank & (0u - rank), peer = rank ^ bit;
        const auto k = detail::levels(bit);
        auto ticket = dma_submit(
            args, {base[peer] + buffers[peer].scratch_offset + k * width, data, 1, width, width, width,
                   base[peer] + buffers[peer].notify_offset + 4ull * k}
        );
        dma_wait_source(args, ticket);
    } else detail::tile_copy(base[rank] + local.dst_offset, data, width);
}

template <class B, class G>
inline void allgather(const int64_t *args, const G &group, const B &buffers, uint32_t payload_bytes) {
    constexpr auto n = detail::ranks<B>;
    const auto base = detail::validate_windows(args, group, buffers);
    const auto rank = group.rank();
    const auto &local = buffers[rank];
    const uint64_t width = payload_bytes;
    constexpr auto steps = detail::levels(n), active = 1u << steps, extra = n - active;
    detail::require_capacity(width && width <= UINT32_MAX / n);
    const auto full = n * width;
    for (uint32_t r = 0; r < n; ++r) {
        const auto &b = buffers[r];
        detail::require_capacity(b.src_bytes >= width && b.dst_bytes >= full);
        detail::require_storage(b, allgather_requirements(n, r, payload_bytes));
    }

    const auto lane = rank < 2 * extra ? rank / 2 : rank - extra;
    // Odd members send their input to the representative and await their final result.
    if (rank < 2 * extra && (rank & 1)) {
        const auto peer = rank - 1;
        auto ticket = dma_submit(
            args, {base[peer] + buffers[peer].dst_offset + rank * width, base[rank] + local.src_offset, 1, width, width,
                   width, base[peer] + buffers[peer].notify_offset + 4ull * (steps)}
        );
        dma_wait_source(args, ticket);
        dma_wait_notify(
            args, detail::subscribe_next(args, base[rank] + local.notify_offset, full, local.counter_count)
        );
        return;
    }
    const auto data = base[rank] + local.dst_offset;
    detail::tile_copy(data + rank * width, base[rank] + local.src_offset, width);
    if (lane < extra) {
        dma_wait_notify(
            args,
            detail::subscribe_next(args, base[rank] + local.notify_offset + 4ull * (steps), width, local.counter_count)
        );
    }
    for (unsigned k = 0; k < steps; ++k) {
        const auto bit = 1u << k;
        const auto other = lane ^ bit, peer = detail::boundary(other, extra);
        const auto own = lane & ~(bit - 1), away = other & ~(bit - 1);
        const auto mine = detail::boundary(own, extra) * width, theirs = detail::boundary(away, extra) * width;
        const auto own_bytes = detail::boundary(own + bit, extra) * width - mine;
        const auto peer_bytes = detail::boundary(away + bit, extra) * width - theirs;
        auto sub =
            detail::subscribe_next(args, base[rank] + local.notify_offset + 4ull * k, peer_bytes, local.counter_count);
        auto ticket = dma_submit(
            args, {base[peer] + buffers[peer].dst_offset + mine, data + mine, 1, own_bytes, own_bytes, own_bytes,
                   base[peer] + buffers[peer].notify_offset + 4ull * k}
        );
        dma_wait_notify(args, sub);
        dma_wait_source(args, ticket);
    }
    if (lane < extra) {
        const auto peer = rank + 1;
        auto ticket = dma_submit(
            args,
            {base[peer] + buffers[peer].dst_offset, data, 1, full, full, full, base[peer] + buffers[peer].notify_offset}
        );
        dma_wait_source(args, ticket);
    }
}

template <class T = float, class B>
inline void
reduce_scatter(const int64_t *args, const Group &group, const B &buffers, uint32_t payload_bytes, ReduceOp op) {
    constexpr auto n = detail::ranks<B>;
    const auto base = detail::validate_windows(args, group, buffers);
    const auto rank = group.rank();
    const auto &local = buffers[rank];
    const uint64_t width = payload_bytes;
    detail::validate_reduction<T>(buffers, payload_bytes, op);
    constexpr auto steps = detail::levels(n), active = 1u << steps, extra = n - active;
    detail::require_capacity(width && width <= UINT32_MAX / n);
    const auto full = n * width;
    for (uint32_t r = 0; r < n; ++r) {
        const auto &b = buffers[r];
        detail::require_capacity(b.src_bytes >= full && b.dst_bytes >= width);
        detail::require_storage(b, reduce_scatter_requirements<T>(n, r, payload_bytes));
    }

    const auto lane = rank < 2 * extra ? rank / 2 : rank - extra;
    // Odd members send their input to the representative and await their final result.
    if (rank < 2 * extra && (rank & 1)) {
        const auto peer = rank - 1;
        auto ticket = dma_submit(
            args, {base[peer] + buffers[peer].scratch_offset + detail::rs_blocks(n, lane, steps) * width,
                   base[rank] + local.src_offset, 1, full, full, full,
                   base[peer] + buffers[peer].notify_offset + 4ull * (steps)}
        );
        dma_wait_source(args, ticket);
        dma_wait_notify(
            args, detail::subscribe_next(args, base[rank] + local.notify_offset, width, local.counter_count)
        );
        return;
    }
    const auto data = base[rank] + local.scratch_offset;
    detail::tile_copy(data, base[rank] + local.src_offset, full);
    if (lane < extra) {
        dma_wait_notify(
            args,
            detail::subscribe_next(args, base[rank] + local.notify_offset + 4ull * (steps), full, local.counter_count)
        );
        detail::tile_reduce<T>(data, data + detail::rs_blocks(n, lane, steps) * width, full, op);
    }
    for (unsigned k = 0; k < steps; ++k) {
        const auto bit = active >> (k + 1);
        const auto other = lane ^ bit, peer = detail::boundary(other, extra);
        const auto own = lane & ~(bit - 1), away = other & ~(bit - 1);
        const auto mine = detail::boundary(own, extra) * width, theirs = detail::boundary(away, extra) * width;
        const auto own_bytes = detail::boundary(own + bit, extra) * width - mine;
        const auto peer_bytes = detail::boundary(away + bit, extra) * width - theirs;
        auto sub =
            detail::subscribe_next(args, base[rank] + local.notify_offset + 4ull * k, own_bytes, local.counter_count);
        auto ticket = dma_submit(
            args, {base[peer] + buffers[peer].scratch_offset + detail::rs_blocks(n, other, k) * width, data + theirs, 1,
                   peer_bytes, peer_bytes, peer_bytes, base[peer] + buffers[peer].notify_offset + 4ull * k}
        );
        dma_wait_notify(args, sub);
        detail::tile_reduce<T>(data + mine, data + detail::rs_blocks(n, lane, k) * width, own_bytes, op);
        dma_wait_source(args, ticket);
    }
    detail::tile_copy(base[rank] + local.dst_offset, data + rank * width, width);
    if (lane < extra) {
        const auto peer = rank + 1;
        auto ticket = dma_submit(
            args, {base[peer] + buffers[peer].dst_offset, data + peer * width, 1, width, width, width,
                   base[peer] + buffers[peer].notify_offset}
        );
        dma_wait_source(args, ticket);
    }
}

template <class T = float, class B, class G>
inline void allreduce(const int64_t *args, const G &group, const B &buffers, uint32_t payload_bytes, ReduceOp op) {
    constexpr auto n = detail::ranks<B>;
    const auto base = detail::validate_windows(args, group, buffers);
    const auto rank = group.rank();
    const auto &local = buffers[rank];
    const uint64_t width = payload_bytes;
    detail::validate_reduction<T>(buffers, payload_bytes, op);
    constexpr auto steps = detail::levels(n), active = 1u << steps, extra = n - active;
    // Each stage has a separate receive slice, including uneven element counts.
    std::array<uint64_t, steps + 1> offsets{};
    offsets[steps] = detail::allreduce_slices<T>(steps, payload_bytes, [&](unsigned k, uint64_t offset) {
        offsets[k] = offset;
    });
    for (uint32_t r = 0; r < n; ++r) {
        const auto &b = buffers[r];
        detail::require_capacity(b.src_bytes >= width && b.dst_bytes >= width);
        detail::require_storage(b, detail::allreduce_storage<T>(n, r, payload_bytes, offsets[steps]));
    }

    if (rank >= active) {
        const auto peer = rank - active;
        auto ticket = dma_submit(
            args, {base[peer] + buffers[peer].scratch_offset + offsets[steps], base[rank] + local.src_offset, 1, width,
                   width, width, base[peer] + buffers[peer].notify_offset + 4ull * (2 * steps)}
        );
        dma_wait_source(args, ticket);
        dma_wait_notify(
            args, detail::subscribe_next(args, base[rank] + local.notify_offset, width, local.counter_count)
        );
        return;
    }
    const auto data = base[rank] + local.dst_offset;
    detail::tile_copy(data, base[rank] + local.src_offset, width);
    if (rank < extra) {
        dma_wait_notify(
            args, detail::subscribe_next(
                      args, base[rank] + local.notify_offset + 4ull * (2 * steps), width, local.counter_count
                  )
        );
        detail::tile_reduce<T>(data, base[rank] + local.scratch_offset + offsets[steps], width, op);
    }
    struct Slice {
        uint64_t begin, bytes;
    };
    std::array<Slice, steps> given{};
    Slice keep{0, width};
    // ReduceScatter sends the discarded half and accumulates only the retained half.
    for (unsigned k = 0; k < steps; ++k) {
        const auto bit = active >> (k + 1), peer = rank ^ bit;
        const auto low = keep.bytes / sizeof(T) / 2 * sizeof(T);
        Slice give{keep.begin + low, keep.bytes - low};
        keep.bytes = low;
        if (rank & bit) std::swap(keep, give);
        given[k] = give;
        auto sub =
            detail::subscribe_next(args, base[rank] + local.notify_offset + 4ull * k, keep.bytes, local.counter_count);
        DmaEvent ticket{};
        if (give.bytes)
            ticket = dma_submit(
                args, {base[peer] + buffers[peer].scratch_offset + offsets[k], data + give.begin, 1, give.bytes,
                       give.bytes, give.bytes, base[peer] + buffers[peer].notify_offset + 4ull * k}
            );

        dma_wait_notify(args, sub);
        detail::tile_reduce<T>(data + keep.begin, base[rank] + local.scratch_offset + offsets[k], keep.bytes, op);
        if (give.bytes) dma_wait_source(args, ticket);
    }
    // AllGather reverses the pairs and fills the missing output slices directly.
    for (unsigned k = steps; k-- > 0;) {
        const auto peer = rank ^ (active >> (k + 1)), slot = steps + k;
        auto sub = detail::subscribe_next(
            args, base[rank] + local.notify_offset + 4ull * slot, given[k].bytes, local.counter_count
        );
        DmaEvent ticket{};
        if (keep.bytes)
            ticket = dma_submit(
                args, {base[peer] + buffers[peer].dst_offset + keep.begin, data + keep.begin, 1, keep.bytes, keep.bytes,
                       keep.bytes, base[peer] + buffers[peer].notify_offset + 4ull * slot}
            );

        dma_wait_notify(args, sub);
        if (keep.bytes) dma_wait_source(args, ticket);
        keep.begin = std::min(keep.begin, given[k].begin);
        keep.bytes += given[k].bytes;
    }
    if (rank < extra) {
        const auto peer = rank + active;
        auto ticket = dma_submit(
            args, {base[peer] + buffers[peer].dst_offset, data, 1, width, width, width,
                   base[peer] + buffers[peer].notify_offset}
        );
        dma_wait_source(args, ticket);
    }
}

template <class B>
inline void alltoall(const int64_t *args, const Group &group, const B &buffers, uint32_t payload_bytes) {
    constexpr auto n = detail::ranks<B>;
    const auto base = detail::validate_windows(args, group, buffers);
    const auto rank = group.rank();
    const auto &local = buffers[rank];
    const uint64_t width = payload_bytes;
    detail::require_capacity(width && width <= UINT32_MAX / n);
    for (uint32_t r = 0; r < n; ++r) {
        const auto &b = buffers[r];
        detail::require_capacity(b.src_bytes >= width * n && b.dst_bytes >= width * n);
        detail::require_storage(b, alltoall_requirements(n, r, payload_bytes));
    }
    const auto expected = (n - 1) * width;
    std::array<DmaEvent, DmaSlotsPerPe> tickets{};
    unsigned pending = 0;
    for (uint32_t d = 0; d < n; ++d) {
        const auto a = DmaBlock{uint32_t(d * width), uint32_t(rank * width), payload_bytes};
        if (!a.bytes) continue;
        const auto from = base[rank] + local.src_offset + a.src_offset;
        const auto to = base[d] + buffers[d].dst_offset + a.dst_offset;
        if (d == rank) {
            detail::tile_copy(to, from, a.bytes);
            continue;
        }
        if (pending == tickets.size())
            while (pending)
                dma_wait_source(args, tickets[--pending]);
        tickets[pending++] =
            dma_submit(args, {to, from, 1, a.bytes, a.bytes, a.bytes, base[d] + buffers[d].notify_offset});
    }
    while (pending)
        dma_wait_source(args, tickets[--pending]);
    if (expected)
        dma_wait_notify(
            args, detail::subscribe_next(args, base[rank] + local.notify_offset, expected, local.counter_count)
        );
}

template <class B>
inline void
allgatherv(const int64_t *args, const Group &group, const B &buffers, const DmaLayout<detail::ranks<B>> &blocks) {
    constexpr auto n = detail::ranks<B>;
    const auto base = detail::validate_windows(args, group, buffers, true);
    const auto rank = group.rank();
    const auto &local = buffers[rank];
    const auto expected = detail::validate_blocks(buffers, rank, [&](uint32_t s, uint32_t) -> const DmaBlock & {
        return blocks[s];
    });
    std::array<DmaEvent, DmaSlotsPerPe> tickets{};
    unsigned pending = 0;
    for (uint32_t d = 0; d < n; ++d) {
        const auto a = blocks[rank];
        if (!a.bytes) continue;
        const auto from = base[rank] + local.src_offset + a.src_offset;
        const auto to = base[d] + buffers[d].dst_offset + a.dst_offset;
        if (d == rank) {
            detail::tile_copy(to, from, a.bytes);
            continue;
        }
        if (pending == tickets.size())
            while (pending)
                dma_wait_source(args, tickets[--pending]);
        tickets[pending++] =
            dma_submit(args, {to, from, 1, a.bytes, a.bytes, a.bytes, base[d] + buffers[d].notify_offset});
    }
    while (pending)
        dma_wait_source(args, tickets[--pending]);
    if (expected)
        dma_wait_notify(
            args, detail::subscribe_next(args, base[rank] + local.notify_offset, expected, local.counter_count)
        );
}

// The planner checks cross-source collisions and computes the incoming threshold.
// Only this rank's nonempty sends and receive counter are needed at execution.
template <class G>
inline void
alltoallv(const int64_t *args, const G &group, const AllToAllVSend *sends, uint32_t count, AllToAllVReceive receive) {
    const auto &port = dma_port(args);
    if (port.has_tickets(port.engine, get_pe_id()) || (count && !sends))
        throw std::invalid_argument("AllToAllV requires an idle PE and a valid send list");
    const auto rank = group.rank();
    const auto &local = detail::rank_window(args, group, rank);
    auto fits = [](uint32_t offset, uint32_t bytes, uint64_t capacity) {
        return uint64_t(offset) + bytes <= capacity;
    };
    constexpr auto state_bytes = collective_counter_bytes(1);
    if (receive.remote_bytes)
        detail::require_capacity(
            receive.notify_offset % 4 == 0 && fits(receive.notify_offset, state_bytes, local.bytes)
        );
    for (uint32_t i = 0; i < count; ++i) {
        const auto &a = sends[i];
        const auto &dst = detail::rank_window(args, group, a.dst_rank);
        detail::require_capacity(
            a.bytes && fits(a.src_offset, a.bytes, local.bytes) && fits(a.dst_offset, a.bytes, dst.bytes)
        );
        if (receive.remote_bytes)
            detail::require_capacity(!detail::overlaps(a.src_offset, a.bytes, receive.notify_offset, state_bytes));
        if (a.dst_rank != rank) {
            detail::require_capacity(
                dst.base != local.base && a.notify_offset % 4 == 0 && fits(a.notify_offset, state_bytes, dst.bytes) &&
                !detail::overlaps(a.dst_offset, a.bytes, a.notify_offset, state_bytes)
            );
        } else {
            if (receive.remote_bytes)
                detail::require_capacity(!detail::overlaps(a.dst_offset, a.bytes, receive.notify_offset, state_bytes));
            for (uint32_t j = 0; j < count; ++j)
                detail::require_capacity(!detail::overlaps(a.dst_offset, a.bytes, sends[j].src_offset, sends[j].bytes));
        }
        for (uint32_t j = 0; j < i; ++j) {
            const auto &b = sends[j];
            if (a.dst_rank == b.dst_rank)
                detail::require_capacity(
                    (a.dst_rank == rank || a.notify_offset == b.notify_offset) &&
                    !detail::overlaps(a.dst_offset, a.bytes, b.dst_offset, b.bytes)
                );
        }
    }
    std::array<DmaEvent, DmaSlotsPerPe> tickets{};
    unsigned pending = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const auto &a = sends[i];
        const auto from = local.base + a.src_offset;
        if (a.dst_rank == rank) {
            detail::tile_copy(local.base + a.dst_offset, from, a.bytes);
            continue;
        }
        const auto base = detail::rank_window(args, group, a.dst_rank).base;
        if (pending == tickets.size())
            while (pending)
                dma_wait_source(args, tickets[--pending]);
        tickets[pending++] =
            dma_submit(args, {base + a.dst_offset, from, 1, a.bytes, a.bytes, a.bytes, base + a.notify_offset});
    }
    while (pending)
        dma_wait_source(args, tickets[--pending]);
    if (receive.remote_bytes)
        dma_wait_notify(
            args, detail::subscribe_next(args, local.base + receive.notify_offset, receive.remote_bytes, 1)
        );
}
}  // namespace wse
