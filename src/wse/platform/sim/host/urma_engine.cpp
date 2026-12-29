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

#include "urma_engine.h"
#include "batcher_pool.h"
#include "urma_transport.h"
#include "urma_trace.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <utility>
#include <unistd.h>

namespace wse {
namespace {
using Clock = UrmaTransport::Clock;
using Kind = UrmaTransport::Kind;
using Packet = UrmaTransport::Packet;
using Grant = UrmaTransport::Grant;
enum class TicketAction { Test, Wait, Release };

uint64_t engine_id() {
    static std::atomic<uint32_t> serial{0};
    return (uint64_t(getpid()) << 32) | ++serial;
}

uint64_t payload(const UrmaWireTransfer &t) { return t.rows * t.row_bytes; }
uint32_t src(const UrmaWireTransfer &t) { return global_device(t.src_addr); }
uint32_t dst(const UrmaWireTransfer &t) { return global_device(t.dst_addr); }
bool is_read(const UrmaWireTransfer &t) { return t.operation == UrmaOperation::Read; }

bool equal(const UrmaWireTransfer &a, const UrmaWireTransfer &b) {
    auto fields = [](const UrmaWireTransfer &t) {
        return std::tie(
            t.src_addr, t.dst_addr, t.src_core, t.dst_core, t.rows, t.row_bytes, t.src_stride_bytes, t.dst_stride_bytes,
            t.notify_addr, t.notify_value, t.operation
        );
    };
    return fields(a) == fields(b);
}
bool no_grant(Grant g) { return same_batcher_grant(g, {}); }

void check_rows(uint64_t size, uint64_t offset, uint64_t rows, uint64_t width, uint64_t stride) {
    if (offset >= size || width > size - offset || (rows > 1 && stride > (size - offset - width) / (rows - 1)))
        throw std::out_of_range("WSE URMA transfer exceeds application region");
}

void check_address(uint64_t address, uint64_t rows, uint64_t width, uint64_t stride) {
    const auto low = global_l2_address(address);
    if (!low) throw std::invalid_argument("invalid WSE URMA global address");
    check_rows(L2AddressMask + 1, low, rows, width, stride);
}

std::vector<UrmaRegion> validate(uint32_t cores, const std::vector<UrmaRegion> &regions, MemoryWindow batcher) {
    if (!cores || cores > MAX_CORE_COUNT || !batcher.base || !batcher.bytes || batcher.base % BatcherAlignment ||
        batcher.bytes > UINT64_MAX - batcher.base || regions.empty())
        throw std::invalid_argument("invalid WSE URMA local memory");
    for (size_t i = 0; i < regions.size(); ++i) {
        const auto &r = regions[i];
        if ((r.core != GLOBAL_MEMORY && (r.core < 0 || static_cast<uint32_t>(r.core) >= cores)) || !r.logical_base ||
            r.logical_base > L2AddressMask || !r.native_base || !r.bytes ||
            r.bytes > L2AddressMask + 1 - r.logical_base || r.bytes > UINT64_MAX - r.native_base ||
            (r.native_base < batcher.base + batcher.bytes && batcher.base < r.native_base + r.bytes))
            throw std::invalid_argument("invalid WSE URMA application region");
        for (size_t j = 0; j < i; ++j) {
            const auto &other = regions[j];
            if (r.core == other.core ||
                (r.logical_base < other.logical_base + other.bytes && other.logical_base < r.logical_base + r.bytes) ||
                (r.native_base < other.native_base + other.bytes && other.native_base < r.native_base + r.bytes))
                throw std::invalid_argument("overlapping WSE URMA regions");
        }
    }
    return regions;
}

}  // namespace

struct UrmaService::State {
    std::mutex mutex;
    std::condition_variable changed;
    void *context = nullptr;
    void (*progress)(void *) noexcept = nullptr;
    bool stopping = false;
    std::thread thread;

    State() :
        thread([this] {
            std::unique_lock lock(mutex);
            for (;;) {
                changed.wait(lock, [&] {
                    return stopping || context;
                });
                if (stopping) return;
                auto *job = context;
                const auto execute = progress;
                lock.unlock();
                execute(job);
                lock.lock();
                context = nullptr;
                progress = nullptr;
                changed.notify_all();
            }
        }) {}

    ~State() {
        {
            std::lock_guard lock(mutex);
            if (context) std::terminate();
            stopping = true;
        }
        changed.notify_all();
        thread.join();
    }
};

UrmaService::UrmaService() :
    state_(std::make_unique<State>()) {}
UrmaService::~UrmaService() = default;

void UrmaService::start(void *context, void (*progress)(void *) noexcept) {
    auto &s = *state_;
    {
        std::lock_guard lock(s.mutex);
        if (!context || !progress || s.context || s.stopping)
            throw std::logic_error("invalid WSE URMA service dispatch");
        s.context = context;
        s.progress = progress;
    }
    s.changed.notify_all();
}

void UrmaService::wait(void *context) noexcept {
    auto &s = *state_;
    std::unique_lock lock(s.mutex);
    s.changed.wait(lock, [&] {
        return s.context != context;
    });
}

struct UrmaEngine::State {
    struct Access {
        uint64_t base = 0, rows = 0, width = 0, stride = 0, notify = 0;
    };

    struct Ticket {
        uint64_t id{};
        UrmaWireTransfer transfer{};
        bool complete{};
        uint64_t sequence{};
        uint32_t peer{};
        uint64_t access{};
    };
    enum class Phase { Pending, AllocQueued, AwaitGrant, AwaitAck, AwaitReady, Ready, Dma, AwaitDone, Complete };
    struct Request {
        Packet packet;
        Phase phase = Phase::Pending;
        uint32_t slot{};
        uint64_t access{};
        std::optional<DmaEvent> dma{};
        uint32_t *notify_word = nullptr;
    };
    struct AllocJob {
        uint64_t id, order;
        bool local;
        uint32_t bypasses = 0;
    };

    const uint32_t device, cores;
    const uint64_t identity = engine_id();
    const std::vector<UrmaRegion> regions;
    const MemoryWindow batcher;
    UrmaTransport transport;
    UrmaTrace trace;
    UrmaBatcherMapper map_batcher;
    UrmaDmaPort dma;
    UrmaAccessCheck check_access;
    BatcherPool pool;
    std::vector<bool> participants;
    std::vector<int32_t> ranks;
    std::mutex mutex;
    std::vector<Ticket> tickets;
    std::vector<std::atomic<uint32_t>> pe_tickets;
    std::deque<uint32_t> pending;
    std::vector<uint64_t> sequences;
    uint64_t next_id = 0, next_access = 0;
    // The mutex protects local PE and peer admissions from overlapping
    // notification words and in-flight application payload (including holes).
    std::map<uint64_t, Access> active_access;
    size_t active_notifies = 0;

    // The service exclusively owns all logical request and control-message state.
    std::vector<std::deque<Request>> outgoing, incoming;
    std::vector<uint64_t> received, completed_local, completed_remote;
    std::vector<std::deque<Packet>> request_messages, progress_messages;
    uint32_t flush_cursor = 0, alloc_cursor = 0;
    uint64_t alloc_order = 0;
    std::vector<std::deque<AllocJob>> allocations;
    std::set<uint64_t> publishing;
    std::atomic<bool> stopping{false};
    bool started = false;

    State(
        const std::string &path, const std::vector<int32_t> &devices, uint32_t device, uint32_t cores,
        const std::vector<UrmaRegion> &regions, MemoryWindow batcher, UrmaBatcherMapper mapper, UrmaDmaPort dma,
        UrmaAccessCheck access
    ) :
        device(device),
        cores(cores),
        regions(validate(cores, regions, batcher)),
        batcher(batcher),
        transport(path, devices, device, cores * PE_PER_CORE * UrmaSlotsPerPe),
        trace(path, identity),
        map_batcher(std::move(mapper)),
        dma(std::move(dma)),
        check_access(std::move(access)),
        pool(batcher.bytes),
        participants(devices.size(), true),
        ranks(devices),
        tickets(cores * PE_PER_CORE * UrmaSlotsPerPe),
        pe_tickets(cores * PE_PER_CORE),
        sequences(devices.size()),
        outgoing(devices.size()),
        incoming(devices.size()),
        received(devices.size()),
        completed_local(devices.size()),
        completed_remote(devices.size()),
        request_messages(devices.size()),
        progress_messages(devices.size()),
        allocations(devices.size()) {
        for (auto &count : pe_tickets)
            count.store(0, std::memory_order_relaxed);
        if (!map_batcher || !this->dma.submit || !this->dma.test || !this->dma.release || !check_access)
            throw std::invalid_argument("incomplete WSE URMA Engine binding");
    }

    uint32_t peer_index(uint32_t id) const {
        const auto peer = transport.index(id);
        if (!participants[peer]) throw std::invalid_argument("WSE URMA Device is outside the group run");
        return peer;
    }

    void set_participants(const std::vector<int32_t> &ids) {
        std::vector<bool> selected(transport.size(), false);
        for (auto id : ids) {
            const auto peer = transport.index(id);
            if (selected[peer] || !transport.ticket_capacity(peer))
                throw std::invalid_argument("missing or duplicate WSE URMA group endpoint");
            selected[peer] = true;
        }
        if (ids.size() < 2 || !selected[transport.index(device)])
            throw std::invalid_argument("invalid WSE URMA group participation");
        for (size_t i = 0; i < selected.size(); ++i)
            if (!selected[i] && transport.ticket_capacity(i))
                throw std::invalid_argument("unexpected WSE URMA endpoint");
        participants = std::move(selected);
        ranks = ids;
    }

    uint64_t local(
        uint64_t address, int32_t core, uint64_t rows, uint64_t width, uint64_t stride, bool write, bool notify = false,
        bool local_source = false
    ) const {
        if (global_device(address) != device || core < -1 || core >= static_cast<int32_t>(cores))
            throw std::invalid_argument("invalid WSE URMA local endpoint");
        const auto low = global_l2_address(address);
        for (const auto &r : regions) {
            if (low < r.logical_base || low - r.logical_base >= r.bytes) continue;
            if ((r.core == GLOBAL_MEMORY && notify) || (r.core != GLOBAL_MEMORY && r.core != core))
                throw std::invalid_argument("WSE URMA endpoint Core mismatch");
            // A zero-byte request still must refer to a valid bound endpoint.
            const auto actual_width = rows ? width : 1;
            const auto actual_rows = rows ? rows : 1;
            const auto offset = low - r.logical_base;
            check_rows(r.bytes, offset, actual_rows, actual_width, stride);
            const auto result = r.native_base + offset;
            if (notify && result % alignof(uint32_t)) throw std::invalid_argument("unaligned WSE URMA notification");
            check_access(result, actual_rows, actual_width, stride, write, notify, local_source);
            return result;
        }
        throw std::out_of_range("WSE URMA address outside local application region");
    }

    void check_transfer(const UrmaWireTransfer &t) const {
        if ((t.operation != UrmaOperation::Write && t.operation != UrmaOperation::Read) || src(t) == dst(t) ||
            t.src_core < -1 || t.dst_core < -1 || t.src_core >= static_cast<int32_t>(cores) ||
            t.dst_core >= static_cast<int32_t>(cores) || (!t.rows != !t.row_bytes) || (!t.rows && !t.notify_addr) ||
            (t.rows && t.row_bytes > UrmaMaxPayloadBytes / t.rows))
            throw std::invalid_argument("invalid WSE URMA transfer");
        peer_index(src(t));
        peer_index(dst(t));
        if (t.rows > 1 && t.dst_stride_bytes < t.row_bytes)
            throw std::invalid_argument("WSE URMA destination rows overlap");
        check_address(t.src_addr, t.rows, t.row_bytes, t.src_stride_bytes);
        check_address(t.dst_addr, t.rows, t.row_bytes, t.dst_stride_bytes);
        if (t.notify_addr) {
            if (global_device(t.notify_addr) != dst(t) || t.notify_addr % alignof(uint32_t) || !t.notify_value)
                throw std::invalid_argument("invalid WSE URMA notification");
            check_address(t.notify_addr, 1, sizeof(uint32_t), 0);
            // The word cannot intersect any nonempty destination row.
            if (t.rows) {
                const auto target = global_l2_address(t.dst_addr);
                const auto notify = global_l2_address(t.notify_addr);
                const auto last = notify + sizeof(uint32_t) - 1;
                if (last >= target) {
                    const auto row = t.rows == 1 ? 0 : std::min(t.rows - 1, (last - target) / t.dst_stride_bytes);
                    const auto start = target + row * t.dst_stride_bytes;
                    if (notify < start + t.row_bytes) throw std::invalid_argument("notification overlaps URMA payload");
                }
            }
        } else if (t.notify_value) throw std::invalid_argument("invalid disabled WSE URMA notification");

        if (src(t) == device)
            (void)local(t.src_addr, t.src_core, t.rows, t.row_bytes, t.src_stride_bytes, false, false, !is_read(t));
        if (dst(t) == device) {
            (void)local(t.dst_addr, t.dst_core, t.rows, t.row_bytes, t.dst_stride_bytes, true);
            if (t.notify_addr) (void)local(t.notify_addr, t.dst_core, 1, sizeof(uint32_t), 0, true, true);
        }
    }

    void check_worker(uint32_t worker) const {
        if (worker >= tickets.size() / UrmaSlotsPerPe) throw std::invalid_argument("invalid WSE URMA PE");
        if (transport.failed() || stopping.load()) throw std::runtime_error("WSE URMA run cancelled");
    }

    static bool overlaps_notify(const Access &payload_access, uint64_t notify) {
        if (!notify || !payload_access.rows || notify + sizeof(uint32_t) - 1 < payload_access.base) return false;
        const auto row = payload_access.stride ?
                             std::min(
                                 payload_access.rows - 1,
                                 (notify + sizeof(uint32_t) - 1 - payload_access.base) / payload_access.stride
                             ) :
                             0;
        return notify < payload_access.base + row * payload_access.stride + payload_access.width;
    }

    Access access_for(const UrmaWireTransfer &t) const {
        const bool local_dst = dst(t) == device;
        return {
            global_l2_address(local_dst ? t.dst_addr : t.src_addr), t.rows, t.row_bytes,
            local_dst ? t.dst_stride_bytes : t.src_stride_bytes, local_dst ? global_l2_address(t.notify_addr) : 0
        };
    }

    uint64_t reserve_access(const Access &access) {
        if (!access.rows && !access.notify) return 0;
        if (access.notify || active_notifies)
            for (const auto &[id, other] : active_access) {
                if (overlaps_notify(access, other.notify) || overlaps_notify(other, access.notify))
                    throw std::invalid_argument("WSE URMA notification conflicts with in-flight payload");
            }
        if (next_access == UINT64_MAX) throw std::overflow_error("WSE URMA access identity exhausted");
        const auto id = ++next_access;
        active_access.emplace(id, access);
        if (access.notify) ++active_notifies;
        return id;
    }

    void release_access(uint64_t id) {
        if (!id) return;
        const auto it = active_access.find(id);
        if (it == active_access.end()) throw std::logic_error("invalid WSE URMA access identity");
        if (it->second.notify) --active_notifies;
        active_access.erase(it);
    }

    int32_t logical_core(uint64_t low) const {
        for (const auto &r : regions)
            if (low >= r.logical_base && low - r.logical_base < r.bytes) return r.core;
        return -1;
    }

    UrmaWireTransfer wire_transfer(uint32_t worker, const UrmaTransfer &request) const {
        if (request.peer_rank >= ranks.size() || ranks[request.peer_rank] == static_cast<int32_t>(device))
            throw std::invalid_argument("invalid WSE URMA peer rank");
        if (request.operation != UrmaOperation::Write && request.operation != UrmaOperation::Read)
            throw std::invalid_argument("invalid WSE URMA operation");
        const auto remote = static_cast<uint32_t>(ranks[request.peer_rank]);
        const auto core = static_cast<int32_t>(worker / PE_PER_CORE);
        const bool read = request.operation == UrmaOperation::Read;
        // The Device group's logical memory geometry is common. The owner
        // validates its actual memory region and access role at admission.
        // Public operands have one address space on both endpoints. The
        // owner translates its L2 address to a native pointer only in local().
        const auto src_addr = global_address(read ? remote : device, request.src_addr);
        const auto dst_addr = global_address(read ? device : remote, request.dst_addr);
        const auto notify_addr =
            request.notify_addr ? global_address(read ? device : remote, request.notify_addr) : uint64_t{0};
        const auto src_core = read ? logical_core(request.src_addr) : core;
        auto dst_core = read ? core : logical_core(request.dst_addr);
        if (!read && dst_core == GLOBAL_MEMORY && notify_addr) dst_core = logical_core(request.notify_addr);
        return {
            src_addr,
            dst_addr,
            src_core,
            dst_core,
            request.rows,
            request.row_bytes,
            request.src_stride_bytes,
            request.dst_stride_bytes,
            notify_addr,
            request.notify_value,
            request.operation
        };
    }

    UrmaEvent submit(uint32_t worker, const UrmaTransfer &request) {
        check_worker(worker);
        const auto t = wire_transfer(worker, request);
        check_transfer(t);
        const auto peer = peer_index(is_read(t) ? src(t) : dst(t));
        if (is_read(t) && payload(t)) pool.check_size(payload(t));
        std::lock_guard lock(mutex);
        check_worker(worker);
        for (uint32_t i = 0; i < UrmaSlotsPerPe; ++i) {
            const auto slot = worker * UrmaSlotsPerPe + i;
            if (tickets[slot].id) continue;
            if (next_id == UINT64_MAX || sequences[peer] == UINT64_MAX)
                throw std::overflow_error("WSE URMA request identity exhausted");
            const auto access = reserve_access(access_for(t));
            try {
                pending.push_back(slot);
            } catch (...) {
                release_access(access);
                throw;
            }
            tickets[slot] = {++next_id, t, false, ++sequences[peer], peer, access};
            pe_tickets[worker].fetch_add(1, std::memory_order_release);
            trace.transfer("submit", t, next_id, tickets[slot].sequence);
            transport.wake();
            return {slot, next_id, identity};
        }
        throw std::runtime_error("WSE URMA PE submission slots full");
    }

    bool test(uint32_t worker, UrmaEvent event, TicketAction action = TicketAction::Test) {
        check_worker(worker);
        std::lock_guard lock(mutex);
        if (event.engine != identity || !event.id || event.slot >= tickets.size() ||
            event.slot / UrmaSlotsPerPe != worker || tickets[event.slot].id != event.id)
            throw std::logic_error("stale or foreign WSE URMA ticket");
        auto &ticket = tickets[event.slot];
        if (action == TicketAction::Release) {
            if (!ticket.complete) throw std::logic_error("WSE URMA transfer still in flight");
            trace.transfer("release", ticket.transfer, event.id, ticket.sequence);
            ticket.id = 0;
            pe_tickets[worker].fetch_sub(1, std::memory_order_release);
        } else if (action == TicketAction::Wait && ticket.complete) {
            trace.transfer("wait_done", ticket.transfer, event.id, ticket.sequence);
        }
        return ticket.complete;
    }

    template <class Predicate, class OnTimeout>
    void until(Predicate ready, uint32_t timeout_ms, OnTimeout on_timeout) {
        const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
        for (;;) {
            const auto stamp = transport.snapshot();
            if (ready()) return;
            if (transport.failed()) throw std::runtime_error("WSE URMA run cancelled");
            if (Clock::now() >= deadline) {
                on_timeout();
                cancel();
                throw std::runtime_error("WSE URMA wait timed out");
            }
            transport.wait(stamp, deadline);
        }
    }

    void wait_notify(uint32_t worker, uint64_t address, uint32_t expected, uint32_t timeout_ms) {
        check_worker(worker);
        if (!address || !expected || address % alignof(uint32_t))
            throw std::invalid_argument("invalid WSE URMA notification wait");
        const auto core = worker / PE_PER_CORE;
        const auto global = global_address(device, address);
        const auto *word = reinterpret_cast<const uint32_t *>(local(global, core, 1, sizeof(uint32_t), 0, true, true));
        uint64_t access;
        {
            std::lock_guard lock(mutex);
            check_worker(worker);
            access = reserve_access({0, 0, 0, 0, global_l2_address(global)});
        }
        try {
            uint32_t observed = 0;
            until(
                [&] {
                    observed = __atomic_load_n(word, __ATOMIC_ACQUIRE);
                    if (observed > expected) throw std::runtime_error("missed WSE URMA notification epoch");
                    return observed == expected;
                },
                timeout_ms,
                [&] {
                    trace.timeout(worker, global, core, expected, observed);
                }
            );
            trace.consume(global, core, expected, worker);
        } catch (...) {
            std::lock_guard lock(mutex);
            release_access(access);
            throw;
        }
        std::lock_guard lock(mutex);
        release_access(access);
    }

    void queue(uint32_t peer, const Packet &packet, Kind kind) {
        auto message = packet;
        message.kind = kind;
        auto &list = UrmaTransport::initial(kind) ? request_messages[peer] : progress_messages[peer];
        // Each logical request produces at most one pending message per queue;
        // the bounds are proportional to declared PE tickets, not pool size.
        if (list.size() > tickets.size() + transport.ticket_capacity(peer))
            throw std::runtime_error("WSE URMA control capacity exhausted");
        list.push_back(message);
    }

    bool flush() {
        bool changed = false;
        // Rotate the first peer on each pass instead of continually consuming
        // all eight slots on the lowest-numbered lane.
        const auto start = flush_cursor;
        flush_cursor = (flush_cursor + 1) % transport.size();
        for (auto *queues : {&progress_messages, &request_messages}) {
            bool sent;
            do {
                sent = false;
                for (uint32_t i = 0; i < transport.size(); ++i) {
                    const auto peer = (start + i) % transport.size();
                    // In particular, publish Read's Done before dispatching
                    // a newer initial request on that same issuer/peer lane.
                    if (queues == &request_messages && !progress_messages[peer].empty()) continue;
                    auto &q = (*queues)[peer];
                    if (!q.empty() && transport.send(peer, q.front())) {
                        q.pop_front();
                        changed = sent = true;
                    }
                }
            } while (sent);
        }
        return changed;
    }

    static Request *find(std::deque<Request> &list, uint64_t id) {
        auto it = std::find_if(list.begin(), list.end(), [&](const Request &r) {
            return r.packet.id == id;
        });
        return it == list.end() ? nullptr : &*it;
    }
    static void match(const Request &r, const Packet &p, bool grant = true) {
        if (r.packet.sequence != p.sequence || !equal(r.packet.transfer, p.transfer) ||
            (grant && !same_batcher_grant(r.packet.grant, p.grant)))
            throw std::invalid_argument("WSE URMA request/grant mismatch");
    }

    bool admit() {
        std::lock_guard lock(mutex);
        const bool changed = !pending.empty();
        while (!pending.empty()) {
            const auto slot = pending.front();
            pending.pop_front();
            const auto &t = tickets[slot];
            outgoing[t.peer].push_back(
                {{Kind::Reserve, t.id, t.sequence, t.transfer, {}}, Phase::Pending, slot, t.access}
            );
        }
        return changed;
    }

    void finish_ticket(Request &r, uint32_t peer) {
        std::lock_guard lock(mutex);
        auto &ticket = tickets[r.slot];
        if (ticket.id != r.packet.id || ticket.complete || r.packet.sequence != completed_local[peer] + 1)
            throw std::logic_error("invalid WSE URMA ticket completion order");
        release_access(r.access);
        r.access = 0;
        ticket.complete = true;
        r.phase = Phase::Complete;
        ++completed_local[peer];
        transport.wake();
    }

    void check_grant(Grant g, const UrmaWireTransfer &t, MemoryWindow region) const {
        if (!payload(t)) {
            if (!no_grant(g)) throw std::invalid_argument("unexpected zero-payload URMA grant");
            return;
        }
        if (!g.generation || g.bytes != payload(t) || !region.base || g.offset % BatcherAlignment ||
            g.offset >= region.bytes || batcher_rounded_bytes(g.bytes) > region.bytes - g.offset ||
            g.offset > UINT64_MAX - region.base || g.bytes > UINT64_MAX - region.base - g.offset)
            throw std::invalid_argument("invalid WSE URMA Batcher grant");
    }

    void write_stage(Request &r, uint32_t peer) {
        const auto &t = r.packet.transfer;
        if (payload(t)) {
            const auto area = map_batcher(dst(t));
            check_grant(r.packet.grant, t, area);
            const auto *source = reinterpret_cast<const std::byte *>(
                local(t.src_addr, t.src_core, t.rows, t.row_bytes, t.src_stride_bytes, false, false, !is_read(t))
            );
            auto *target = reinterpret_cast<std::byte *>(area.base + r.packet.grant.offset);
            if (transport.failed()) throw std::runtime_error("WSE URMA stage cancelled");
            for (uint64_t row = 0; row < t.rows; ++row)
                std::memcpy(target + row * t.row_bytes, source + row * t.src_stride_bytes, t.row_bytes);
        } else if (!no_grant(r.packet.grant)) throw std::invalid_argument("invalid empty URMA stage");
        // Queue publication is release ordered after every native Batcher write.
        trace.transfer("stage_ready", t, 0, r.packet.sequence);
        queue(peer, r.packet, Kind::StageReady);
    }

    void begin_request(uint32_t peer, const Packet &p) {
        if (p.sequence <= received[peer]) return;
        // A locally completed Read may have returned its ticket before the
        // peer observes Done; at most one such Read precedes the live tickets.
        if (!p.id || p.sequence != received[peer] + 1 ||
            incoming[peer].size() >= uint64_t(transport.ticket_capacity(peer)) + 1)
            throw std::runtime_error("invalid WSE URMA request sequence");
        const auto &t = p.transfer;
        check_transfer(t);
        if (is_read(t)) {
            if (p.kind != Kind::ReadRequest || src(t) != device || dst(t) != transport.device(peer) ||
                (payload(t) ? (!p.grant.generation || p.grant.bytes != payload(t)) : !no_grant(p.grant)))
                throw std::invalid_argument("invalid WSE URMA Read request");
        } else {
            if (dst(t) != device || src(t) != transport.device(peer) || !no_grant(p.grant) ||
                p.kind != (payload(t) ? Kind::Reserve : Kind::Notify))
                throw std::invalid_argument("invalid WSE URMA Write request");
            if (payload(t)) pool.check_size(payload(t));
        }
        {
            std::lock_guard lock(mutex);
            const auto access = reserve_access(access_for(t));
            incoming[peer].push_back({p, Phase::Pending, 0, access});
        }
        ++received[peer];
    }

    void receive_progress(uint32_t peer, const Packet &p) {
        if (p.kind == Kind::Grant || p.kind == Kind::Ack || (p.kind == Kind::StageReady && is_read(p.transfer))) {
            if (p.sequence <= completed_local[peer]) return;
            auto *r = find(outgoing[peer], p.id);
            if (!r) throw std::invalid_argument("unknown WSE URMA outgoing request");
            match(*r, p, p.kind != Kind::Grant);
            if (p.kind == Kind::Grant) {
                if (r->phase == Phase::AwaitAck && same_batcher_grant(r->packet.grant, p.grant)) return;
                if (r->phase != Phase::AwaitGrant || is_read(r->packet.transfer))
                    throw std::invalid_argument("unexpected URMA Grant");
                r->packet.grant = p.grant;
                write_stage(*r, peer);
                r->phase = Phase::AwaitAck;
            } else if (p.kind == Kind::Ack) {
                if (r->phase != Phase::AwaitAck || is_read(r->packet.transfer))
                    throw std::invalid_argument("unexpected URMA ACK");
                finish_ticket(*r, peer);
            } else {
                if (r->phase == Phase::Ready || r->phase == Phase::Dma) return;
                if (r->phase != Phase::AwaitReady || !is_read(r->packet.transfer))
                    throw std::invalid_argument("unexpected URMA Read StageReady");
                r->phase = Phase::Ready;
            }
        } else if (p.kind == Kind::Done || p.kind == Kind::StageReady) {
            if (p.sequence <= completed_remote[peer]) return;
            auto *r = find(incoming[peer], p.id);
            if (!r) throw std::invalid_argument("unknown WSE URMA incoming request");
            match(*r, p);
            if (p.kind == Kind::Done) {
                if (r->phase != Phase::AwaitDone || !is_read(r->packet.transfer))
                    throw std::invalid_argument("unexpected URMA Done");
                r->phase = Phase::Complete;
            } else {
                if (r->phase == Phase::Ready || r->phase == Phase::Dma) return;
                if (r->phase != Phase::AwaitReady || is_read(r->packet.transfer))
                    throw std::invalid_argument("unexpected URMA Write StageReady");
                r->phase = Phase::Ready;
            }
        } else throw std::invalid_argument("unknown URMA progress message");
    }

    bool receive() {
        bool changed = false;
        for (bool request : {false, true})
            for (uint32_t peer = 0; peer < transport.size(); ++peer) {
                if (!participants[peer]) continue;
                if (auto packet = transport.receive(peer, request)) {
                    if (request) begin_request(peer, *packet);
                    else receive_progress(peer, *packet);
                    changed = true;
                }
            }
        return changed;
    }

    void enqueue_allocation(uint32_t peer, Request &r, bool local_request) {
        if (alloc_order == UINT64_MAX) throw std::overflow_error("WSE URMA allocation order exhausted");
        allocations[peer].push_back({r.packet.id, ++alloc_order, local_request});
        r.phase = Phase::AllocQueued;
    }

    bool allocate() {
        bool changed = false;
        for (;;) {
            auto oldest = static_cast<uint32_t>(transport.size());
            for (uint32_t peer = 0; peer < transport.size(); ++peer) {
                if (!allocations[peer].empty() &&
                    (oldest == transport.size() || allocations[peer].front().order < allocations[oldest].front().order))
                    oldest = peer;
            }
            if (oldest == transport.size()) return changed;
            auto &head = allocations[oldest].front();
            // A blocked head may be bypassed by other lanes for one transport
            // depth of grants. Thereafter no younger grant consumes capacity
            // until the oldest head fits, allowing outstanding grants to drain.
            const bool reserved = head.bypasses >= UrmaTransport::Depth;
            const auto start = reserved ? oldest : alloc_cursor;
            const auto count = reserved ? 1u : static_cast<uint32_t>(transport.size());
            bool granted = false;
            for (uint32_t i = 0; i < count; ++i) {
                const auto peer = (start + i) % transport.size();
                auto &lane = allocations[peer];
                if (lane.empty()) continue;
                const auto job = lane.front();
                auto *r = find(job.local ? outgoing[peer] : incoming[peer], job.id);
                if (!r || r->phase != Phase::AllocQueued) throw std::logic_error("invalid WSE URMA allocation job");
                const auto grant = pool.allocate(payload(r->packet.transfer));
                if (!grant) continue;
                if (peer != oldest) ++head.bypasses;
                r->packet.grant = *grant;
                trace.transfer("grant", r->packet.transfer, 0, r->packet.sequence);
                if (job.local) {
                    trace.transfer("ipc_ready", r->packet.transfer, r->packet.id, r->packet.sequence);
                    queue(peer, r->packet, Kind::ReadRequest);
                } else {
                    queue(peer, r->packet, Kind::Grant);
                }
                r->phase = Phase::AwaitReady;
                lane.pop_front();
                alloc_cursor = (peer + 1) % transport.size();
                granted = changed = true;
                break;
            }
            if (!granted) return changed;
        }
    }

    bool schedule_requests() {
        bool changed = false;
        for (uint32_t peer = 0; peer < transport.size(); ++peer) {
            auto &local = outgoing[peer];
            for (auto &r : local) {
                const auto &t = r.packet.transfer;
                if (is_read(t)) {
                    if (r.phase == Phase::Pending && &r == &local.front()) {
                        if (payload(t)) {
                            enqueue_allocation(peer, r, true);
                        } else {
                            trace.transfer("ipc_ready", t, r.packet.id, r.packet.sequence);
                            queue(peer, r.packet, Kind::ReadRequest);
                            r.phase = Phase::AwaitReady;
                        }
                        changed = true;
                    }
                    // A Read is a barrier for later requests to this peer.
                    break;
                }
                if (r.phase != Phase::Pending) continue;
                trace.transfer("ipc_ready", t, r.packet.id, r.packet.sequence);
                queue(peer, r.packet, payload(t) ? Kind::Reserve : Kind::Notify);
                r.phase = payload(t) ? Phase::AwaitGrant : Phase::AwaitAck;
                changed = true;
            }
            auto &remote = incoming[peer];
            for (auto &r : remote) {
                const auto &t = r.packet.transfer;
                if (is_read(t)) {
                    if (r.phase == Phase::Pending && &r == &remote.front()) {
                        trace.transfer("read_response", t, 0, r.packet.sequence);
                        write_stage(r, peer);
                        r.phase = Phase::AwaitDone;
                        changed = true;
                    }
                    break;
                }
                if (r.phase != Phase::Pending) continue;
                if (payload(t)) {
                    enqueue_allocation(peer, r, false);
                } else r.phase = Phase::Ready;
                changed = true;
            }
        }
        return changed;
    }

    bool begin_dma(Request &r) {
        const auto &t = r.packet.transfer;
        if (t.notify_addr) {
            // Separate lanes cannot publish the same word concurrently.
            if (publishing.count(t.notify_addr)) return false;
            r.notify_word =
                reinterpret_cast<uint32_t *>(local(t.notify_addr, t.dst_core, 1, sizeof(uint32_t), 0, true, true));
            if (__atomic_load_n(r.notify_word, __ATOMIC_ACQUIRE) >= t.notify_value)
                throw std::runtime_error("duplicate or stale WSE URMA notification epoch");
        }
        if (payload(t)) {
            check_grant(r.packet.grant, t, batcher);
            const auto destination = local(t.dst_addr, t.dst_core, t.rows, t.row_bytes, t.dst_stride_bytes, true);
            const DmaTransfer transfer{destination,
                                       batcher.base + r.packet.grant.offset,
                                       t.rows,
                                       t.row_bytes,
                                       t.row_bytes,
                                       t.dst_stride_bytes,
                                       0};
            auto event = dma.submit(transfer);
            if (!event) return false;
            r.dma = *event;
            trace.transfer("dma_submit", t, 0, r.packet.sequence);
        }
        if (t.notify_addr) publishing.insert(t.notify_addr);
        r.phase = Phase::Dma;
        return true;
    }

    bool commit(Request &r, uint32_t peer, bool local_request) {
        if (r.phase != Phase::Dma || (r.dma && !dma.test(*r.dma))) return false;
        const auto &t = r.packet.transfer;
        if (r.dma) {
            dma.release(*r.dma);
            r.dma.reset();
            pool.release(r.packet.grant);
            trace.transfer("dma_complete", t, 0, r.packet.sequence);
        }
        trace.transfer("rx_write", t, 0, r.packet.sequence);
        if (!transport.try_commit()) throw std::runtime_error("WSE URMA commit cancelled");
        if (r.notify_word) {
            const auto ready = trace.now();
            __atomic_store_n(r.notify_word, t.notify_value, __ATOMIC_RELEASE);
            trace.transfer("notify", t, 0, r.packet.sequence, ready);
            publishing.erase(t.notify_addr);
        }
        trace.transfer("commit", t, 0, r.packet.sequence);
        queue(peer, r.packet, local_request ? Kind::Done : Kind::Ack);
        if (local_request) finish_ticket(r, peer);
        else r.phase = Phase::Complete;
        transport.wake();
        return true;
    }

    bool commit_ordered() {
        bool changed = false;
        for (uint32_t peer = 0; peer < transport.size(); ++peer) {
            for (bool local_request : {true, false}) {
                auto &q = local_request ? outgoing[peer] : incoming[peer];
                if (q.empty()) continue;
                auto &r = q.front();
                if (r.phase == Phase::Ready) changed |= begin_dma(r);
                if (r.phase == Phase::Dma) changed |= commit(r, peer, local_request);
                if (r.phase == Phase::Complete) {
                    if (!local_request) {
                        if (r.packet.sequence != completed_remote[peer] + 1)
                            throw std::logic_error("invalid URMA remote completion order");
                        ++completed_remote[peer];
                        std::lock_guard lock(mutex);
                        release_access(r.access);
                    }
                    q.pop_front();
                    changed = true;
                }
            }
        }
        return changed;
    }

    bool idle() const {
        if (!pool.empty() || !publishing.empty() || !transport.traffic_empty()) return false;
        for (const auto &lane : allocations)
            if (!lane.empty()) return false;
        for (const auto *q : {&outgoing, &incoming})
            for (const auto &lane : *q)
                if (!lane.empty()) return false;
        for (const auto *q : {&request_messages, &progress_messages})
            for (const auto &lane : *q)
                if (!lane.empty()) return false;
        return true;
    }

    void cancel() noexcept {
        if (transport.cancel()) trace.cancel(device);
    }

    void drain_failed_dma() {
        if (dma.drain) {
            dma.drain();
            return;
        }
        for (auto *requests : {&incoming, &outgoing})
            for (auto &lane : *requests)
                for (auto &r : lane)
                    if (r.dma) {
                        const auto ticket = *r.dma;
                        while (true) {
                            const auto stamp = transport.snapshot();
                            if (dma.test(ticket)) break;
                            transport.wait(stamp, Clock::now() + std::chrono::milliseconds(100), true);
                        }
                        dma.release(ticket);
                        r.dma.reset();
                    }
    }

    void progress() noexcept {
        constexpr auto interval = std::chrono::milliseconds(100);
        constexpr auto drain_timeout = std::chrono::seconds(30);
        auto quiesced_at = Clock::time_point::max();
        auto probe = Clock::now() + interval;
        transport.activate();
        try {
            for (;;) {
                const auto stamp = transport.snapshot();
                if (transport.failed()) break;
                if (Clock::now() >= probe) {
                    transport.check_peers();
                    probe = Clock::now() + interval;
                }
                if (quiesced_at != Clock::time_point::max()) {
                    if (transport.all_participants_quiesced()) return;
                    if (Clock::now() >= quiesced_at + drain_timeout)
                        throw std::runtime_error("WSE URMA peer did not confirm quiescence");
                    transport.wait(stamp, probe);
                    continue;
                }
                bool changed = flush();
                changed |= receive();
                changed |= admit();
                changed |= commit_ordered();
                changed |= schedule_requests();
                changed |= allocate();
                changed |= flush();
                if (stopping.load() && transport.drained() && idle()) {
                    transport.check_peers();
                    transport.quiesce();
                    quiesced_at = Clock::now();
                    continue;
                }
                if (!changed) transport.wait(stamp, probe);
            }
        } catch (const std::exception &error) {
            if (!transport.failed()) std::fprintf(stderr, "WSE URMA Device %u: %s\n", device, error.what());
            cancel();
        }
        try {
            // No new stage writes can occur after cancellation. All accepted DMA
            // work and remote writers must finish before the backing can be reused.
            drain_failed_dma();
            transport.quiesce();
            const auto deadline = Clock::now() + drain_timeout;
            while (!transport.all_quiesced()) {
                const auto stamp = transport.snapshot();
                if (Clock::now() >= deadline)
                    throw std::runtime_error("WSE URMA peer failed to drain; terminate Device context");
                if (!transport.all_quiesced()) transport.wait(stamp, std::min(deadline, Clock::now() + interval), true);
            }
        } catch (const std::exception &error) {
            std::fprintf(stderr, "WSE URMA Device %u: unable to drain: %s\n", device, error.what());
            // Drain is a required backend contract; never publish false quiescence.
            std::terminate();
        }
    }
};

UrmaEngine::UrmaEngine(
    UrmaService &service, const std::string &path, const std::vector<int32_t> &devices, uint32_t device, uint32_t cores,
    const std::vector<UrmaRegion> &regions, MemoryWindow batcher, UrmaBatcherMapper mapper, UrmaDmaPort dma,
    UrmaAccessCheck access
) :
    service_(service),
    state_(
        std::make_unique<State>(
            path, devices, device, cores, regions, batcher, std::move(mapper), std::move(dma), std::move(access)
        )
    ) {}

UrmaEngine::~UrmaEngine() {
    if (!state_->stopping.load()) cancel();
    if (state_->started) service_.wait(state_.get());
}

void UrmaEngine::set_participants(const std::vector<int32_t> &ids) { state_->set_participants(ids); }

void UrmaEngine::start(const std::function<void()> &await_group) {
    auto &s = *state_;
    if (s.started || s.stopping.load()) throw std::logic_error("invalid WSE URMA start");
    if (s.transport.failed()) throw std::runtime_error("WSE URMA run cancelled");
    try {
        if (await_group) await_group();
        s.transport.detach();
        service_.start(&s, [](void *context) noexcept {
            static_cast<State *>(context)->progress();
        });
        s.started = true;
    } catch (...) {
        s.cancel();
        throw;
    }
}

void UrmaEngine::wake() noexcept { state_->transport.wake(); }
void UrmaEngine::cancel() noexcept { state_->cancel(); }

bool UrmaEngine::finish() noexcept {
    auto &s = *state_;
    s.stopping.store(true);
    try {
        if (!s.transport.failed()) {
            {
                std::lock_guard lock(s.mutex);
                for (const auto &ticket : s.tickets)
                    if (ticket.id) throw std::logic_error("unreleased WSE URMA ticket at retirement");
            }
            s.transport.retire();
        }
    } catch (const std::exception &e) {
        std::fprintf(stderr, "WSE URMA Device %u drain: %s\n", s.device, e.what());
        cancel();
    }
    if (s.started) service_.wait(&s);
    return !s.transport.failed();
}

UrmaPort UrmaEngine::port() {
    return {
        state_.get(),
        [](void *p, uint32_t worker, const UrmaTransfer &t) {
            return static_cast<State *>(p)->submit(worker, t);
        },
        [](void *p, uint32_t worker, UrmaEvent e) {
            return static_cast<State *>(p)->test(worker, e);
        },
        [](void *p, uint32_t worker, UrmaEvent e, uint32_t ms) {
            auto &s = *static_cast<State *>(p);
            s.until(
                [&] {
                    return s.test(worker, e, TicketAction::Wait);
                },
                ms,
                [&] {
                    s.trace.timeout(worker, e);
                }
            );
        },
        [](void *p, uint32_t worker, UrmaEvent e) {
            static_cast<State *>(p)->test(worker, e, TicketAction::Release);
        },
        [](void *p, uint32_t worker, uint64_t address, uint32_t value, uint32_t ms) {
            static_cast<State *>(p)->wait_notify(worker, address, value, ms);
        },
        [](void *p, uint32_t worker) {
            auto &s = *static_cast<State *>(p);
            s.check_worker(worker);
            return s.pe_tickets[worker].load(std::memory_order_acquire) != 0;
        },
        [](void *p) {
            static_cast<State *>(p)->cancel();
        }
    };
}
}  // namespace wse
