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

// Linx-TileOP-API #407, option A. Functional wsesim backend, not a TDM timing model.
// The group service owns control slots. Only application payloads occupy local SRAM.
#include "wse/linx_kernel_entry.h"
#include "tensor.h"
#include "wse/dma.h"
#include "wse/group.h"
#include <stdexcept>
#include <type_traits>
#include <algorithm>
#include <array>
#include <cstring>
#include <future>
#include <utility>
#include <vector>
#include <cstddef>
#include <cstdint>

namespace wse::detail {
struct CollectiveAccess {
    static CollectiveWork *pending(const Group &group) { return group.pending(); }
    static const int64_t *args(const Group &group) { return group.args_; }
};
}  // namespace wse::detail

namespace pto {

using wse::DmaAddr;
inline constexpr DmaAddr kDmaUnused{UINT64_MAX};

enum class DmaCollective : uint8_t {
    AllGather,
    Gather,
    AllReduce,
    Reduce,
    Broadcast,
    Scatter,
    ReduceScatter,
    AllToAll,
    AllGatherV,
    AllToAllV
};

// Both displacements are in bytes. The destination is relative to the
// receiving core's tag. AllGatherV uses one block, AllToAllV uses one per peer.
struct DmaBlock {
    uint32_t src_offset, dst_offset, bytes;
};
using DmaLayout = std::vector<DmaBlock>;

enum class DmaAccess : uint8_t { Read, Write };
enum class DmaDelivery : uint8_t { Unicast, Broadcast };
enum class DmaAtomicOp : uint8_t { None, Add };
enum class DmaReduceOp : uint8_t { None, Sum, Max, Min };
enum class DmaType : uint8_t { Bytes, F32, I32 };
enum class DmaTrafficClass : uint8_t { Deterministic, Random };

struct DmaOp {
    DmaAccess access;
    DmaDelivery delivery = DmaDelivery::Unicast;
    DmaAtomicOp atomic = DmaAtomicOp::None;
    DmaReduceOp reduce = DmaReduceOp::None;
    DmaType dtype = DmaType::Bytes;
};

// The deployment tensor anchors the static layout. Relocation is independent
// of the communication source and does not appear in the collective API.
struct ArenaBinding {
    int argument = -1;
    uint64_t tensor_offset = 0;
    size_t element_bytes = 1;

    uint64_t origin(const wse::Group &group) const {
        if (argument < 0) return 0;
        const auto *args = wse::detail::CollectiveAccess::args(group);
        const auto &tensor = *reinterpret_cast<const Tensor *>(args[argument]);
        const auto *ptr = reinterpret_cast<const uint8_t *>(tensor.buffer.addr) + tensor.start_offset * element_bytes;
        const auto offset = group.address(ptr).offset;
        if (offset < tensor_offset) throw std::invalid_argument("invalid collective arena binding");
        return offset - tensor_offset;
    }
};

namespace collective_detail {
constexpr size_t chunk = 512;

struct Request {
    uint32_t tag_id;
    size_t bytes;
    DmaCollective kind;
    DmaOp op;
    DmaTrafficClass traffic;
    uint64_t epoch;
};

// A common [rank][entry] map or distinct [group][rank][entry] maps.
// One rank row applies to every member. Rows follow the declared member order.
template <const auto &Tables>
constexpr decltype(auto) table_for(uint32_t id) {
    if constexpr (std::is_same_v<std::decay_t<decltype(Tables[0][0])>, wse::DmaTag>) {
        return (Tables);
    } else {
        if (id >= std::size(Tables)) throw std::out_of_range("missing collective group table");
        return (Tables[id]);
    }
}

template <const auto &Tables, const auto &Capacities>
constexpr bool valid_tables() {
    constexpr bool shared = std::is_same_v<std::decay_t<decltype(Tables[0][0])>, wse::DmaTag>;
    for (size_t g = 0; g < (shared ? 1 : std::size(Tables)); ++g) {
        for (const auto &row : table_for<Tables>(g)) {
            if (std::size(row) != std::size(Capacities)) return false;
            for (size_t i = 0; i < std::size(row); ++i) {
                if (!Capacities[i] || row[i].tag_id == wse::DmaUntagged) return false;
                for (size_t j = 0; j < i; ++j)
                    if (row[i].tag_id == row[j].tag_id) return false;
            }
        }
    }
    return std::size(Tables) && std::size(Capacities);
}

// All PE-local state is captured on the calling thread. The worker uses only
// explicit ports, never the PE's thread-local get_core_id()/get_pe_id().
class Execution {
    wse::DmaPort dma;
    wse::GroupPort groups;
    uint64_t task;
    uint32_t id, core, pe, rank;
    wse::MemoryWindow local;
    std::vector<wse::GroupMember> members;
    std::vector<wse::CollectiveSlot *> slots;
    std::future<void> worker;

    std::vector<wse::DmaReceiver> receivers;
    uint64_t origin = 0;

    void validate(const Request &q, DmaAddr src, const DmaLayout *layout) const {
        const size_t n = slots.size();
        const auto kind = q.kind;
        const bool variable_exchange = kind == DmaCollective::AllToAllV;
        const bool blocks = variable_exchange || kind == DmaCollective::AllGatherV;
        if (q.tag_id == wse::DmaUntagged || kind > DmaCollective::AllToAllV || q.traffic > DmaTrafficClass::Random ||
            blocks != (layout != nullptr) || (!blocks && (!q.bytes || q.bytes > UINT32_MAX)))
            throw std::invalid_argument("invalid collective descriptor");
        const auto &receiver = receivers[rank];
        const auto index = receiver.lookup(q.tag_id);
        auto absolute = [&](uint64_t offset, uint64_t bytes) {
            if (origin > local.bytes || offset > local.bytes - origin || bytes > local.bytes - origin - offset)
                throw std::out_of_range("collective region outside local SRAM");
            return origin + offset;
        };
        const auto capacity = receiver.capacities[index];
        const auto dst = absolute(receiver.tags[index].dst_offset, capacity);
        if (q.op.access != DmaAccess::Write || q.op.delivery != DmaDelivery::Unicast ||
            q.op.atomic != DmaAtomicOp::None)
            throw std::invalid_argument("wsesim supports Write/Unicast without atomics");
        const bool reduce =
            kind == DmaCollective::AllReduce || kind == DmaCollective::Reduce || kind == DmaCollective::ReduceScatter;
        const bool input = rank == 0 || (kind != DmaCollective::Broadcast && kind != DmaCollective::Scatter);
        const bool output = rank == 0 || (kind != DmaCollective::Gather && kind != DmaCollective::Reduce);
        if (reduce) {
            if (q.op.reduce == DmaReduceOp::None || q.op.reduce > DmaReduceOp::Min ||
                (q.op.dtype != DmaType::F32 && q.op.dtype != DmaType::I32) ||
                (q.bytes | src.offset | (output ? dst : 0)) % 4)
                throw std::invalid_argument("invalid collective reduction");
        } else if (q.op.dtype != DmaType::Bytes || q.op.reduce != DmaReduceOp::None)
            throw std::invalid_argument("invalid collective copy");

        uint64_t in = input ? q.bytes : 0, out = output ? q.bytes : 0;
        if (layout) {
            if (!groups.send_blocks || layout->size() != (variable_exchange ? n : 1))
                throw std::invalid_argument("invalid collective block count");
            in = 0;
            out = capacity;
            for (const auto &block : *layout) {
                if (!block.bytes) continue;
                in = std::max(in, uint64_t(block.src_offset) + block.bytes);
                if (uint64_t(block.dst_offset) + block.bytes > capacity)
                    throw std::out_of_range("collective block exceeds destination capacity");
            }
        } else {
            if (q.bytes > SIZE_MAX / n) throw std::overflow_error("collective size");
            if (kind == DmaCollective::AllToAll) {
                in = out = n * q.bytes;
            } else if (kind == DmaCollective::Scatter || kind == DmaCollective::ReduceScatter) in *= n;
            else if (kind == DmaCollective::Gather || kind == DmaCollective::AllGather) out *= n;
        }
        if ((in && (src.offset > local.bytes || in > local.bytes - src.offset)) ||
            (!in && src.offset != kDmaUnused.offset && (!blocks || src.offset > local.bytes)) || out > capacity ||
            (in && out && src.offset < dst + out && dst < src.offset + in))
            throw std::invalid_argument("invalid or overlapping collective SRAM intervals");
        if (reduce && output) {
            const auto scratch = receiver.scratch;
            const auto inbox = absolute(scratch.offset, scratch.bytes);
            if (inbox % 4 || scratch.bytes < n * std::min(q.bytes, chunk) ||
                (inbox < src.offset + in && src.offset < inbox + scratch.bytes) ||
                (inbox < dst + out && dst < inbox + scratch.bytes))
                throw std::invalid_argument("invalid collective reduction inbox");
        }
    }

    template <class T>
    static void fold(uint64_t dst, const unsigned char *data, size_t bytes, DmaReduceOp op) {
        for (size_t i = 0; i < bytes; i += sizeof(T)) {
            T x, y;
            std::memcpy(&x, reinterpret_cast<void *>(dst + i), sizeof(T));
            std::memcpy(&y, data + i, sizeof(T));
            if (op == DmaReduceOp::Max) x = std::max(x, y);
            else if (op == DmaReduceOp::Min) x = std::min(x, y);
            else if constexpr (std::is_integral_v<T>) {
                uint32_t sum = uint32_t(x) + uint32_t(y);
                std::memcpy(&x, &sum, sizeof(x));
            } else x += y;
            std::memcpy(reinterpret_cast<void *>(dst + i), &x, sizeof(T));
        }
    }

    void execute(Request q, DmaAddr src, const DmaLayout &send) {
        const size_t n = slots.size();
        const auto input = src.offset == kDmaUnused.offset ? 0 : local.base + src.offset;
        std::vector<bool> ready(n);
        auto receiver = [&](unsigned r) {
            if (ready[r]) return;
            groups.descriptor_ready(groups.context, task, id, r, q.epoch, false);
            ready[r] = true;
        };
        auto push = [&](unsigned r, uint64_t offset, uint64_t source, size_t bytes, bool inbox = false) {
            receiver(r);
            const auto m = members[r];
            const wse::DmaPush packet{m.device_id, m.core_id, id, q.tag_id, inbox, offset, source, bytes};
            auto token = dma.push(dma.engine, pe, packet, {receivers.data(), receivers.size()});
            if (!token.id) return;  // Self copy completed locally.
            dma.wait(dma.engine, token);
            dma.release(dma.engine, token);
        };
        // One logical multicast. The simulator expands its destinations into
        // per-core DMA pushes, including a local copy for the sender.
        auto multicast = [&](uint64_t offset, uint64_t source, size_t bytes) {
            for (unsigned r = 0; r < n; ++r)
                push(r, offset, source, bytes);
        };
        if (q.kind == DmaCollective::Broadcast) {
            if (!rank) multicast(0, input, q.bytes);
        } else if (q.kind == DmaCollective::Scatter) {
            if (!rank)
                for (unsigned r = 0; r < n; ++r)
                    push(r, 0, input + r * q.bytes, q.bytes);
        } else if (q.kind == DmaCollective::AllGatherV) {
            const auto &b = send.front();
            if (b.bytes) multicast(b.dst_offset, input + b.src_offset, b.bytes);
        } else if (q.kind == DmaCollective::AllToAll) {
            // Read in destination order and write in source order.
            for (unsigned r = 0; r < n; ++r)
                push(r, rank * q.bytes, input + r * q.bytes, q.bytes);
        } else if (q.kind == DmaCollective::AllToAllV) {
            for (unsigned r = 0; r < n; ++r) {
                const auto &b = send[r];
                if (b.bytes) push(r, b.dst_offset, input + b.src_offset, b.bytes);
            }
        } else if (q.kind == DmaCollective::AllGather) {
            multicast(rank * q.bytes, input, q.bytes);
        } else if (q.kind == DmaCollective::Gather) {
            push(0, rank * q.bytes, input, q.bytes);
        } else {
            const bool all = q.kind == DmaCollective::AllReduce;
            const bool scatter = q.kind == DmaCollective::ReduceScatter;
            const auto width = std::min(chunk, q.bytes);
            const auto &target = receivers[rank];
            const auto inbox = local.base + origin + target.scratch.offset;
            const auto result = local.base + origin + target.tags[target.lookup(q.tag_id)].dst_offset;
            // Each owner receives one disjoint slot per source. AllReduce assigns
            // one stripe per owner per wave. ReduceScatter assigns one shard per owner.
            for (size_t wave = 0; wave < q.bytes; wave += all ? n * width : width) {
                if (wave) groups.sync(groups.context, task, id, core, pe);  // Protect inbox reuse.
                const size_t owners = all ? std::min(n, (q.bytes - wave + width - 1) / width) : scatter ? n : 1;
                for (unsigned r = 0; r < owners; ++r) {
                    const auto offset = wave + (all ? r * width : 0);
                    const auto source = input + offset + (scatter ? r * q.bytes : 0);
                    push(r, rank * width, source, std::min(width, q.bytes - offset), true);
                }
                groups.sync(groups.context, task, id, core, pe);  // All contributions are visible.
                if (rank >= owners) continue;
                const auto offset = wave + (all ? rank * width : 0);
                const auto len = std::min(width, q.bytes - offset);
                const auto dst = result + offset;
                std::memcpy(reinterpret_cast<void *>(dst), reinterpret_cast<const void *>(inbox), len);
                for (unsigned r = 1; r < n; ++r) {
                    const auto *row = reinterpret_cast<const unsigned char *>(inbox + r * width);
                    if (q.op.dtype == DmaType::F32) fold<float>(dst, row, len, q.op.reduce);
                    else fold<int32_t>(dst, row, len, q.op.reduce);
                }
                if (all)
                    for (unsigned r = 0; r < n; ++r)
                        if (r != rank) push(r, offset, dst, len);
            }
        }
    }

public:
    Execution(const int64_t *args, const wse::Group &group) :
        dma(wse::dma_port(args)),
        groups(reinterpret_cast<const GlobalContext *>(args[SPMD_GLOBAL_CONTEXT_INDEX])->groups),
        task(reinterpret_cast<const LocalContext *>(args[SPMD_LOCAL_CONTEXT_INDEX])->task_ref),
        id(group.id()),
        core(get_core_id()),
        pe(get_pe_id()) {
        if (!dma.sram_window || !groups.collective_slot || !groups.descriptor_ready || !dma.push)
            throw std::logic_error("collective service unavailable");
        rank = group.rank();
        for (unsigned i = 0; i < group.size(); ++i) {
            const auto m = group.member(i);
            for (const auto &other : members)
                if (other.device_id == m.device_id && other.core_id == m.core_id)
                    throw std::invalid_argument("collective requires one PE per Core");
            members.push_back(m);
            if (i == rank) local = dma.sram_window(dma.engine, m.device_id, m.core_id);
            slots.push_back(groups.collective_slot(groups.context, task, id, i));
        }
    }
    ~Execution() {
        if (worker.valid()) worker.wait();
    }
    uint32_t group_id() const { return id; }
    bool busy() const { return worker.valid(); }

    template <const auto &Tables, const auto &Capacities>
    void submit(
        Request q, DmaAddr src, const DmaLayout *layout, wse::DmaScratch scratch, const ArenaBinding &arena,
        const wse::Group &group
    ) {
        try {
            if (busy()) throw std::logic_error("busy collective engine");
            if (receivers.empty()) {
                const auto &table = table_for<Tables>(id);
                if (std::size(table) != 1 && std::size(table) < slots.size())
                    throw std::invalid_argument("missing collective rank table");
                origin = arena.origin(group);
                slots[rank]->origin = origin;
                for (unsigned r = 0; r < slots.size(); ++r) {
                    const auto &row = table[std::size(table) == 1 ? 0 : r];
                    const auto &member = members[r];
                    receivers.push_back(
                        {member.device_id, member.core_id, id, std::data(row), std::data(Capacities), std::size(row),
                         &slots[r]->origin, scratch}
                    );
                }
            }
            validate(q, src, layout);
            DmaLayout send;
            if (layout) {
                send = *layout;
                auto *writes = groups.send_blocks(groups.context, task, id, rank);
                for (size_t r = 0; r < slots.size(); ++r) {
                    const auto &b = send[send.size() == 1 ? 0 : r];
                    writes[r] = {b.dst_offset, b.bytes};
                }
            }
            auto &slot = *slots[rank];
            slot.tag_id = q.tag_id;
            slot.has_layout = layout != nullptr;
            slot.bytes = q.bytes;
            slot.kind = static_cast<uint8_t>(q.kind);
            slot.reduce = static_cast<uint8_t>(q.op.reduce);
            slot.dtype = static_cast<uint8_t>(q.op.dtype);
            slot.traffic = static_cast<uint8_t>(q.traffic);
            q.epoch = slot.published + 1;
            groups.descriptor_ready(groups.context, task, id, rank, q.epoch, true);
            worker = std::async(std::launch::async, [this, q, src, send = std::move(send)] {
                try {
                    execute(q, src, send);
                } catch (...) {
                    groups.abort(groups.context, "WSE collective execution failed");
                    throw;
                }
            });
        } catch (...) {
            groups.abort(groups.context, "WSE collective submission failed");
            throw;
        }
    }
    void drain(uint32_t group_id) {
        if (id != group_id || !worker.valid()) return;
        worker.get();
    }
};
inline Execution &execution(const wse::Group &group) {
    auto *inv = wse::detail::CollectiveAccess::pending(group);
    if (!inv) throw std::logic_error("collective requires an active WSE invocation");
    if (inv->state && static_cast<Execution *>(inv->state)->group_id() != group.id()) {
        if (static_cast<Execution *>(inv->state)->busy()) throw std::logic_error("sync before changing group");
        inv->destroy(inv->state);
        inv->state = nullptr;
    }
    if (!inv->state) {
        inv->state = new Execution(wse::detail::CollectiveAccess::args(group), group);
        inv->drain = [](void *p, uint32_t id) {
            static_cast<Execution *>(p)->drain(id);
        };
        inv->destroy = [](void *p) {
            delete static_cast<Execution *>(p);
        };
    }
    return *static_cast<Execution *>(inv->state);
}
}  // namespace collective_detail

// Each kernel layout binds its tags, independent capacity checks and optional
// reduction scratch once. Synchronize explicitly before reusing the buffers.
template <const auto &Tables, const auto &Capacities>
struct CollectiveApi {
    static_assert(collective_detail::valid_tables<Tables, Capacities>(), "invalid or duplicate collective tag");
    ArenaBinding arena{};
    wse::DmaScratch scratch{};

    void operator()(
        DmaAddr src, size_t bytes, DmaCollective kind, const wse::Group &group, DmaOp op, DmaTrafficClass traffic,
        uint32_t tag_id
    ) const {
        collective_detail::execution(group).submit<Tables, Capacities>(
            {tag_id, bytes, kind, op, traffic, 0}, src, nullptr, scratch, arena, group
        );
    }

    void operator()(
        DmaAddr src, const DmaLayout &layout, DmaCollective kind, const wse::Group &group, DmaOp op,
        DmaTrafficClass traffic, uint32_t tag_id
    ) const {
        collective_detail::execution(group).submit<Tables, Capacities>(
            {tag_id, 0, kind, op, traffic, 0}, src, &layout, scratch, arena, group
        );
    }
};
}  // namespace pto
