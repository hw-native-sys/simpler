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
#include "scheduler/scheduler_graph.h"
#include "sram_access.h"
#include "sram_storage.h"
#include "urma_transport.h"
#include "wse/dma_counter.h"
#include "wse/global_address.h"
#include "wse/group_types.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <unistd.h>

namespace wse {
namespace {
using Clock = UrmaTransport::Clock;
using Kind = UrmaTransport::Kind;
using Packet = UrmaTransport::Packet;
using Grant = UrmaTransport::Grant;
// Batcher allocation and DMA work are bounded independently of the public request.
constexpr uint64_t MaxStageBytes = 256 * 1024;

constexpr uint64_t BatcherAlignment = 128;

constexpr uint64_t batcher_rounded_bytes(uint64_t bytes) {
    return (bytes + BatcherAlignment - 1) / BatcherAlignment * BatcherAlignment;
}

bool same_batcher_grant(Grant a, Grant b) {
    return a.offset == b.offset && a.bytes == b.bytes && a.generation == b.generation;
}

// The run's communication service owns this variable-length interval pool.
// Peer admission and ordering remain with the request state machine.
class BatcherPool {
    uint64_t serial_ = 0;
    std::map<uint64_t, uint64_t> free_;
    size_t allocated_ = 0;

public:
    explicit BatcherPool(uint64_t capacity) { free_[0] = capacity; }
    std::optional<Grant> allocate(uint64_t bytes) {
        const auto size = batcher_rounded_bytes(bytes);
        for (auto it = free_.begin(); it != free_.end(); ++it) {
            if (it->second < size) continue;
            const Grant grant{it->first, bytes, ++serial_};
            const auto rest = it->second - size;
            free_.erase(it);
            if (rest) free_[grant.offset + size] = rest;
            ++allocated_;
            return grant;
        }
        return {};
    }
    void release(Grant grant) {
        --allocated_;
        auto offset = grant.offset;
        auto size = batcher_rounded_bytes(grant.bytes);
        auto next = free_.lower_bound(offset);
        if (next != free_.begin()) {
            auto prev = std::prev(next);
            if (prev->first + prev->second == offset) {
                offset = prev->first;
                size += prev->second;
                free_.erase(prev);
            }
        }
        if (next != free_.end() && offset + size == next->first) {
            size += next->second;
            free_.erase(next);
        }
        free_.emplace(offset, size);
    }
    bool empty() const { return !allocated_; }
};

uint64_t engine_id() {
    static std::atomic<uint32_t> serial{0};
    return (uint64_t(getpid()) << 32) | ++serial;
}

uint64_t payload(const UrmaTransfer &t) { return t.rows * t.row_bytes; }
bool is_read(const UrmaTransfer &t) { return t.operation == UrmaOperation::Read; }

UrmaTransfer stage_transfer(const UrmaTransfer &full, uint64_t cursor, uint64_t limit) {
    const auto row = cursor / full.row_bytes;
    const auto offset = cursor % full.row_bytes;
    auto part = full;
    // The complete geometry has already been validated in check_transfer.
    part.src += row * full.src_stride_bytes + offset;
    part.dst += row * full.dst_stride_bytes + offset;
    if (!offset && full.row_bytes <= limit) {
        part.rows = std::min(full.rows - row, limit / full.row_bytes);
    } else {
        part.rows = 1;
        part.row_bytes = std::min(full.row_bytes - offset, limit);
    }
    return part;
}

void check_grant_extent(const UrmaTransfer &full, uint64_t cursor, Grant grant) {
    if (!grant.generation || !grant.bytes || grant.bytes > MaxStageBytes || cursor >= payload(full) ||
        payload(stage_transfer(full, cursor, grant.bytes)) != grant.bytes)
        throw std::invalid_argument("invalid WSE URMA stage grant");
}

void check_rows(uint64_t size, uint64_t offset, uint64_t rows, uint64_t width, uint64_t stride) {
    if (offset >= size || width > size - offset || (rows > 1 && stride > (size - offset - width) / (rows - 1)))
        throw std::out_of_range("WSE URMA transfer exceeds application region");
}

}  // namespace

struct UrmaEngine::State {
    struct Ticket {
        uint64_t id{};
        UrmaTransfer transfer{};
        bool complete{}, from_graph{};
        uint64_t sequence{};
        uint32_t core{};
    };
    enum class Phase { Pending, AwaitGrant, AwaitReady, Ready, Dma, AwaitFinal, Complete };
    struct Request {
        Packet packet;
        uint32_t core;
        Phase phase = Phase::Pending;
        uint32_t slot{};
        DmaEvent dma{};  // Valid only in Phase::Dma.
        uint64_t cursor = 0;
        uint64_t alloc_order = 0;  // Nonzero only while this stage waits for local Batcher space.
    };
    struct PeerState {
        uint64_t submitted = 0, received = 0;
        std::deque<Request> outgoing, incoming;
        std::deque<Packet> requests, progress;
        size_t next_write = 0;

        // Local Reads and incoming Writes share this Device's Batcher. Only the
        // head Read is eligible. Walk waiting Writes once per allocation pass.
        Request *next_allocation() {
            while (next_write < incoming.size() && !incoming[next_write].alloc_order)
                ++next_write;
            auto *write = next_write < incoming.size() ? &incoming[next_write] : nullptr;
            if (outgoing.empty() || !outgoing.front().alloc_order) return write;
            auto &read = outgoing.front();
            return !write || read.alloc_order < write->alloc_order ? &read : write;
        }
    };

    const uint32_t device;
    const uint64_t identity = engine_id();
    const std::vector<UrmaRegion> regions;
    // Use the immutable scheduler image directly. Peer Devices need not record
    // the same Graphs or submit them in the same order.
    struct Boundaries {
        const SchedulerGraphInstance *instances{};
        uint64_t count{};
    };
    Boundaries graphs;
    const SchedulerNativeGraphHeader *header{};
    uint64_t graph_base{};
    bool mixed{};
    const MemoryWindow batcher;
    UrmaTransport transport;
    const SramStorage &storage;
    const DmaEngines &dma;
    uint32_t in_flight = 0;
    BatcherPool pool;
    mutable std::mutex mutex;
    std::vector<Ticket> tickets;
    std::deque<uint32_t> pending;
    uint64_t next_id = 0;

    // Only the submit sequence needs the PE mutex. The service owns all peer queues.
    std::vector<PeerState> peers;
    uint32_t flush_cursor = 0, alloc_cursor = 0, bypasses = 0;
    uint64_t alloc_order = 0;
    std::atomic<bool> stopping{false};
    std::function<void()> cancel_run;
    bool started = false;

    State(
        GroupRun &group, uint32_t device, std::vector<UrmaRegion> regions, const SramStorage &storage,
        const DmaEngines &dma, const SchedulerGraphView *graph
    ) :
        device(device),
        regions(std::move(regions)),
        batcher(storage.batcher_window()),
        transport(group),
        storage(storage),
        dma(dma),
        pool(batcher.bytes),
        tickets(dma.size() * PE_PER_CORE * UrmaSlotsPerPe),
        peers(transport.size()) {
        if (!graph || !graph->native_header_offset) return;
        header = SchedulerGraphAccess(*graph).native_header();
        if (!header) throw std::invalid_argument("invalid WSE URMA Graph");
        graph_base = graph->scheduler_state_address;
        graphs = {
            reinterpret_cast<const SchedulerGraphInstance *>(graph_base + header->instances_offset),
            header->instance_count
        };
        if (header->original_task_count > graphs.count) {
            const auto *nodes = reinterpret_cast<const SchedulerNodeBinding *>(graph_base + header->bindings_offset);
            mixed = std::any_of(nodes, nodes + header->node_count, [](const auto &node) {
                return node.kind == SchedulerNodeKind::TOP_KERNEL;
            });
        }
        for (uint32_t i = 0; i < graphs.count; ++i) {
            const auto *instance = scheduler_native_instance_checked(graph_base, *header, i);
            if (!instance ||
                (instance->boundary_tensor_count && !scheduler_native_region_valid(
                                                        UINT64_MAX, instance->boundary_tensors_address,
                                                        instance->boundary_tensor_count, sizeof(Tensor), alignof(Tensor)
                                                    )))
                throw std::invalid_argument("invalid WSE URMA Graph boundary");
        }
    }

    Boundaries local_boundary(uint64_t task) const {
        if (!header) return {};
        const auto *binding = scheduler_native_binding_checked(graph_base, *header, task);
        if (!binding) throw std::invalid_argument("invalid WSE URMA task");
        if (binding->instance_index == SCHEDULER_NATIVE_NO_INSTANCE) return {};
        return {graphs.instances + binding->instance_index, 1};
    }

    const UrmaRegion *find_region(uint64_t low) const {
        for (const auto &r : regions)
            if (low >= r.logical_base && low - r.logical_base < r.bytes) return &r;
        return nullptr;
    }

    // The owner checks the published arguments of this run, including replayed
    // views. A peer may address a subrange, but not holes or adjacent Tensors.
    static bool
    in_graph_boundary(Boundaries boundary, uint64_t address, uint64_t rows, uint64_t width, uint64_t stride) {
        for (uint64_t i = 0; i < boundary.count; ++i) {
            const auto &instance = boundary.instances[i];
            const auto *views = reinterpret_cast<const Tensor *>(instance.boundary_tensors_address);
            for (uint32_t j = 0; j < instance.boundary_tensor_count; ++j) {
                const auto &view = views[j];
                uint64_t base, bytes;
                if (!view.is_device_memory() || !tensor_span(view, base, bytes) || address < base ||
                    address - base >= bytes)
                    continue;
                TensorByteLayout layout{};
                tensor_byte_layout(view, layout);
                if (occupied_rows(layout, address - base, rows, width, stride)) return true;
            }
        }
        return false;
    }

    uint64_t resolve_local(
        Boundaries boundary, uint64_t low, int32_t &core, uint64_t rows, uint64_t width, uint64_t stride,
        bool notify = false
    ) const {
        const auto *r = find_region(low);
        if (!r) throw std::out_of_range("WSE URMA address outside local application region");
        // A passive endpoint takes its Core from the payload SRAM or the GM destination's Notify word.
        if (core == GLOBAL_MEMORY) core = r->core;
        if ((r->core == GLOBAL_MEMORY && notify) || (r->core != GLOBAL_MEMORY && r->core != core))
            throw std::invalid_argument("WSE URMA endpoint Core mismatch");
        const auto offset = low - r->logical_base;
        check_rows(r->bytes, offset, rows, width, stride);
        const auto result = r->native_base + offset;
        if (notify && result % alignof(uint32_t)) throw std::invalid_argument("unaligned WSE URMA notification");
        // Only boundary storage can communicate. A stride hole may cross a private pool.
        const auto &pool = r->graph_pool;
        if (pool.bytes && overlaps_dma_rows(result, rows, width, stride, pool))
            throw std::invalid_argument("WSE URMA accesses graph-private SRAM");
        if (boundary.count && !in_graph_boundary(boundary, result, rows, width, stride))
            throw std::invalid_argument("WSE URMA access outside Graph boundary Tensors");
        return result;
    }

    // Only used for stages derived from an already authorized local request.
    uint64_t translate_local(uint64_t low) const {
        const auto &r = *find_region(low);
        return r.native_base + (low - r.logical_base);
    }

    // Both submission and receipt validate the geometry. Each owner resolves
    // only its own endpoint and checks the remote rows against the L2 address width.
    uint32_t
    check_transfer(const UrmaTransfer &t, bool sending, Boundaries boundary, int32_t core = GLOBAL_MEMORY) const {
        if (t.operation != UrmaOperation::Write && t.operation != UrmaOperation::Read)
            throw std::invalid_argument("invalid WSE URMA operation");
        if (!t.src || !t.dst || t.notify_address > L2AddressMask) throw std::out_of_range("invalid WSE global address");
        if (!t.rows || !t.row_bytes || t.row_bytes > UINT64_MAX / t.rows)
            throw std::invalid_argument("invalid WSE URMA transfer shape");
        if (t.rows > 1 && t.dst_stride_bytes < t.row_bytes)
            throw std::invalid_argument("WSE URMA destination rows overlap");
        if (sending) {
            resolve_local(boundary, t.src, core, t.rows, t.row_bytes, t.src_stride_bytes);
            check_rows(L2AddressMask + 1, t.dst, t.rows, t.row_bytes, t.dst_stride_bytes);
        } else {
            check_rows(L2AddressMask + 1, t.src, t.rows, t.row_bytes, t.src_stride_bytes);
            resolve_local(boundary, t.dst, core, t.rows, t.row_bytes, t.dst_stride_bytes);
        }
        if (t.notify_address) {
            if (payload(t) > UINT32_MAX) throw std::overflow_error("WSE URMA notification byte count overflow");
            if (t.notify_address % alignof(uint32_t)) throw std::invalid_argument("invalid WSE URMA notification");
            if (!sending) resolve_local(boundary, t.notify_address, core, 1, sizeof(uint32_t), 0, true);
            if (overlaps_dma_notify(t)) throw std::invalid_argument("notification overlaps URMA payload");
        }
        return core == GLOBAL_MEMORY ? 0 : core;
    }

    void check_running() const {
        if (transport.failed() || stopping.load()) throw std::runtime_error("WSE URMA run cancelled");
    }

    void check_worker(uint32_t worker) const {
        if (worker >= tickets.size() / UrmaSlotsPerPe) throw std::invalid_argument("invalid WSE URMA PE");
        check_running();
    }

    UrmaTensor local_tensor(
        uint32_t worker, uint64_t native, uint64_t bytes, bool contiguous, const TensorByteLayout &layout
    ) const {
        check_worker(worker);
        if (!valid_tensor_byte_layout(layout, bytes) || (contiguous && layout.dims))
            throw std::invalid_argument("invalid WSE URMA Tensor layout");
        const auto core = static_cast<int32_t>(worker / PE_PER_CORE);
        for (const auto &r : regions) {
            if (native < r.native_base || native - r.native_base >= r.bytes) continue;
            const auto offset = native - r.native_base;
            if (bytes > r.bytes - offset || (r.core != GLOBAL_MEMORY && r.core != core))
                throw std::invalid_argument("invalid WSE URMA Tensor extent or Core");
            const auto flags = UrmaTensorLocal | (contiguous ? UrmaTensorContiguous : 0u);
            return {r.logical_base + offset,          bytes, identity, transport.rank(), flags, 0,
                    UrmaAccessRead | UrmaAccessWrite, layout};
        }
        throw std::invalid_argument("WSE URMA Tensor outside application memory");
    }

    uint32_t peer_rank(uint32_t target) const {
        for (uint32_t r = 0; r < transport.size(); ++r)
            if (r != transport.rank() && transport.device(r) == target) return r;
        throw std::invalid_argument("WSE URMA Tensor target is not a peer in this group");
    }

    uint64_t chunk_limit() const {
        const auto limit = std::min(MaxStageBytes, batcher.bytes / BatcherAlignment * BatcherAlignment);
        if (!limit) throw std::invalid_argument("WSE URMA Batcher smaller than one aligned stage");
        return limit;
    }

    UrmaEvent submit(uint32_t worker, uint64_t task, const UrmaTransfer &t) {
        check_worker(worker);
        const auto peer = t.peer_rank;
        if (peer >= transport.size() || peer == transport.rank())
            throw std::invalid_argument("invalid WSE URMA peer rank");
        const auto boundary = local_boundary(task);
        const auto core = check_transfer(t, !is_read(t), boundary, worker / PE_PER_CORE);
        if (is_read(t)) (void)chunk_limit();
        std::lock_guard lock(mutex);
        check_running();
        for (uint32_t i = 0; i < UrmaSlotsPerPe; ++i) {
            const auto slot = worker * UrmaSlotsPerPe + i;
            if (tickets[slot].id) continue;
            pending.push_back(slot);
            tickets[slot] = {++next_id, t, false, boundary.count != 0, ++peers[peer].submitted, core};
            transport.wake();
            return {slot, next_id, identity};
        }
        throw std::runtime_error("WSE URMA PE submission slots full");
    }

    bool test(uint32_t worker, UrmaEvent event, bool consume = false) {
        check_worker(worker);
        std::lock_guard lock(mutex);
        if (event.engine != identity || !event.id || event.slot >= tickets.size() ||
            event.slot / UrmaSlotsPerPe != worker || tickets[event.slot].id != event.id)
            throw std::logic_error("stale or foreign WSE URMA ticket");
        auto &ticket = tickets[event.slot];
        if (!ticket.complete) return false;
        if (consume) ticket.id = 0;
        return true;
    }

    void check_wait(Clock::time_point deadline, uint64_t counter = 0) {
        if (transport.failed()) throw std::runtime_error("WSE URMA run cancelled");
        if (Clock::now() < deadline) return;
        transport.cancel();
        if (counter) throw std::runtime_error("WSE URMA wait timed out at L2 counter " + std::to_string(counter));
        throw std::runtime_error("WSE URMA wait timed out");
    }

    void wait_source(uint32_t worker, UrmaEvent event) {
        // URMA runs always belong to a Group. A missing peer message must
        // fail the run rather than leave the submitting PE blocked forever.
        const auto deadline = Clock::now() + std::chrono::seconds(GROUP_WAIT_SECONDS);
        for (;;) {
            const auto stamp = transport.snapshot();
            if (test(worker, event, true)) return;
            check_wait(deadline);
            transport.wait(stamp, deadline);
        }
    }

    const uint32_t *subscription_counter(uint32_t worker, UrmaSubscription sub) const {
        check_worker(worker);
        if (sub.engine_ != identity || sub.core_ != worker / PE_PER_CORE)
            throw std::logic_error("WSE URMA subscription belongs to another run or Core");
        return sub.counter_;
    }

    UrmaSubscription subscribe(uint32_t worker, uint64_t task, uint64_t address, uint32_t threshold) {
        check_worker(worker);
        if (!address || address % alignof(uint32_t))
            throw std::invalid_argument("invalid WSE URMA notification address");
        int32_t core = worker / PE_PER_CORE;
        const auto native = resolve_local(local_boundary(task), address, core, 1, sizeof(uint32_t), 0, true);
        return {address, reinterpret_cast<const uint32_t *>(native), identity, threshold, static_cast<uint32_t>(core)};
    }

    bool test_notify(uint32_t worker, UrmaSubscription sub) {
        return __atomic_load_n(subscription_counter(worker, sub), __ATOMIC_ACQUIRE) >= sub.threshold_;
    }

    void wait_notify(uint32_t worker, UrmaSubscription sub) {
        const auto *word = subscription_counter(worker, sub);
        const auto deadline = Clock::now() + std::chrono::seconds(GROUP_WAIT_SECONDS);
        for (;;) {
            const auto observed = __atomic_load_n(word, __ATOMIC_ACQUIRE);
            if (observed >= sub.threshold_) return;
            check_wait(deadline, sub.address_);
            if (!detail::wait_counter_change(word, observed)) throw std::runtime_error("WSE URMA counter wait failed");
        }
    }

    void queue(uint32_t peer, const Packet &packet, Kind kind) {
        auto message = packet;
        message.kind = kind;
        auto &list = UrmaTransport::initial(kind) ? peers[peer].requests : peers[peer].progress;
        list.push_back(message);
    }

    bool flush() {
        bool changed = false;
        // Rotate the first peer on each pass instead of continually consuming
        // all eight slots on the lowest-numbered lane.
        const auto start = flush_cursor;
        flush_cursor = (flush_cursor + 1) % transport.size();
        for (bool initial : {false, true})
            for (uint32_t i = 0; i < transport.size(); ++i) {
                const auto peer = (start + i) % transport.size();
                // Publish Read's Done before a newer request on the same lane.
                auto &lane = peers[peer];
                if (initial && !lane.progress.empty()) continue;
                auto &q = initial ? lane.requests : lane.progress;
                if (!q.empty() && transport.send(peer, q.front())) {
                    q.pop_front();
                    changed = true;
                }
            }
        return changed;
    }

    bool admit() {
        std::lock_guard lock(mutex);
        const bool changed = !pending.empty();
        while (!pending.empty()) {
            const auto slot = pending.front();
            pending.pop_front();
            const auto &t = tickets[slot];
            peers[t.transfer.peer_rank].outgoing.push_back(
                {{Kind::Reserve, t.id, t.sequence, t.transfer, {}, t.from_graph}, t.core, Phase::Pending, slot}
            );
        }
        return changed;
    }

    void finish_ticket(Request &r, uint32_t peer) {
        std::lock_guard lock(mutex);
        auto &ticket = tickets[r.slot];
        if (&r != &peers[peer].outgoing.front()) throw std::logic_error("invalid WSE URMA ticket completion order");
        ticket.complete = true;
        r.phase = Phase::Complete;
        transport.wake();
    }

    void check_grant(Grant g, MemoryWindow region) const {
        if (!region.base || g.offset % BatcherAlignment || g.offset >= region.bytes ||
            batcher_rounded_bytes(g.bytes) > region.bytes - g.offset || g.offset > UINT64_MAX - region.base ||
            g.bytes > UINT64_MAX - region.base - g.offset)
            throw std::invalid_argument("invalid WSE URMA Batcher grant");
    }

    void begin_request(uint32_t peer, const Packet &p) {
        // A locally completed Read may have returned its ticket before the
        // peer observes Done. Group admission guarantees the same Core and ticket count at every rank.
        auto &lane = peers[peer];
        if (!p.id || !p.sequence || p.sequence != lane.received + 1 || lane.incoming.size() >= tickets.size() + 1)
            throw std::runtime_error("invalid WSE URMA request sequence");
        const auto &t = p.transfer;
        const bool read = is_read(t);
        if (t.peer_rank != transport.rank() || p.kind != (read ? Kind::ReadRequest : Kind::Reserve) ||
            (!read && !same_batcher_grant(p.grant, {})))
            throw std::invalid_argument("invalid WSE URMA request");
        // A mixed run can also receive ordinary transfers. A Graph-only owner
        // always enforces its boundary, even when the issuer is an ordinary task.
        if (p.from_graph && !graphs.count)
            throw std::invalid_argument("WSE URMA Graph request requires peer Graph boundary Tensors");
        const auto core = check_transfer(t, read, mixed && !p.from_graph ? Boundaries{} : graphs);
        if (read) check_grant_extent(t, 0, p.grant);
        else (void)chunk_limit();
        lane.incoming.push_back({p, core});
        ++lane.received;
    }

    void receive_progress(uint32_t peer, const Packet &p) {
        auto &lane = peers[peer];
        const bool read = is_read(p.transfer);
        // StageReady travels to the destination. Grants and final confirmations go to the source.
        const bool local_request = read == (p.kind == Kind::StageReady);
        auto &q = local_request ? lane.outgoing : lane.incoming;
        const auto r = std::find_if(q.begin(), q.end(), [&](const Request &request) {
            return request.packet.id == p.id;
        });
        if (r == q.end() || r->packet.sequence != p.sequence || r->packet.transfer.operation != p.transfer.operation ||
            r->packet.transfer.peer_rank != p.transfer.peer_rank ||
            (p.kind != Kind::Grant && !same_batcher_grant(r->packet.grant, p.grant)))
            throw std::invalid_argument("WSE URMA request/grant mismatch");
        if (p.kind == Kind::Grant && r->phase == Phase::AwaitGrant) {
            if (p.grant.generation <= r->packet.grant.generation)
                throw std::invalid_argument("stale WSE URMA stage grant");
            check_grant_extent(r->packet.transfer, r->cursor, p.grant);
            r->packet.grant = p.grant;
            r->phase = read ? Phase::Pending : Phase::Ready;
        } else if (p.kind == Kind::StageReady && r->phase == Phase::AwaitReady) {
            r->phase = Phase::Ready;
        } else if (r->phase == Phase::AwaitFinal && p.kind == (read ? Kind::Done : Kind::Ack)) {
            if (read) r->phase = Phase::Complete;
            else finish_ticket(*r, peer);
        } else {
            throw std::invalid_argument("unexpected WSE URMA progress message");
        }
    }

    bool receive() {
        bool changed = false;
        for (bool request : {false, true})
            for (uint32_t peer = 0; peer < transport.size(); ++peer) {
                if (auto packet = transport.receive(peer, request)) {
                    if (request) begin_request(peer, *packet);
                    else receive_progress(peer, *packet);
                    changed = true;
                }
            }
        return changed;
    }

    bool allocate_one() {
        // Round-robin until the oldest waiting stage has been bypassed by one
        // transport depth. Then let active grants drain until that stage fits.
        Request *oldest = nullptr;
        const bool reserved = bypasses >= UrmaTransport::Depth;
        uint32_t first = alloc_cursor;
        for (uint32_t i = 0; i < transport.size(); ++i) {
            auto *r = peers[i].next_allocation();
            if (r && (!oldest || r->alloc_order < oldest->alloc_order)) {
                oldest = r;
                if (reserved) first = i;
            }
        }
        if (!oldest) return false;
        const auto count = reserved ? 1u : transport.size();
        for (uint32_t i = 0; i < count; ++i) {
            const auto peer = (first + i) % transport.size();
            auto *r = peers[peer].next_allocation();
            if (!r) continue;
            auto &packet = r->packet;
            const auto part = stage_transfer(packet.transfer, r->cursor, chunk_limit());
            const auto grant = pool.allocate(payload(part));
            if (!grant) continue;
            bypasses = r == oldest ? 0 : bypasses + 1;
            alloc_cursor = (peer + 1) % transport.size();
            r->alloc_order = 0;
            r->phase = Phase::AwaitReady;
            packet.grant = *grant;
            const bool initial_read = is_read(packet.transfer) && !r->cursor;
            queue(peer, packet, initial_read ? Kind::ReadRequest : Kind::Grant);
            return true;
        }
        return false;
    }

    bool schedule_requests() {
        bool changed = false;
        for (uint32_t peer = 0; peer < transport.size(); ++peer) {
            auto &lane = peers[peer];
            lane.next_write = 0;
            for (bool outgoing : {true, false}) {
                auto &q = outgoing ? lane.outgoing : lane.incoming;
                for (auto &r : q) {
                    const auto &t = r.packet.transfer;
                    const bool read = is_read(t);
                    const bool sending = outgoing ? !read : read;
                    if (read && &r != &q.front()) break;
                    if (r.phase == Phase::Pending) {
                        if (!sending) {
                            if (!r.alloc_order) r.alloc_order = ++alloc_order;
                        } else if (read) {
                            r.phase = Phase::Ready;
                        } else {
                            queue(peer, r.packet, Kind::Reserve);
                            r.phase = Phase::AwaitGrant;
                            changed = true;
                        }
                    }
                    // Sources may stage several Writes. Only the head may write the final destination.
                    if (sending || &r == &q.front()) {
                        if (r.phase == Phase::Ready) changed |= begin_dma(r, peer, sending);
                        if (r.phase == Phase::Dma && dma[r.core]->try_reap(r.dma)) {
                            --in_flight;
                            finish_dma(r, peer, sending);
                            changed = true;
                        }
                    }
                    // Read is a barrier. A segmented incoming Write has priority
                    // for its next grant over younger Writes on the same lane.
                    if (read || (!sending && payload(t) > chunk_limit())) break;
                }
                if (!q.empty() && q.front().phase == Phase::Complete) {
                    q.pop_front();
                    changed = true;
                }
            }
        }
        while (allocate_one())
            changed = true;
        return changed;
    }

    bool begin_dma(Request &r, uint32_t peer, bool sending) {
        if (in_flight == DmaEngine::RuntimeSlots) return false;
        const auto &grant = r.packet.grant;
        const auto data = stage_transfer(r.packet.transfer, r.cursor, grant.bytes);
        const auto area = sending ? storage.peer_batcher_window(transport.device(peer)) : batcher;
        if (sending) check_grant(grant, area);
        const MemoryWindow stage{area.base + grant.offset, grant.bytes};
        const auto notify = !sending && data.notify_address ? translate_local(data.notify_address) : 0;
        const DmaTransfer transfer =
            sending ? DmaTransfer{stage.base,     translate_local(data.src), data.rows,
                                  data.row_bytes, data.src_stride_bytes,     data.row_bytes} :
                      DmaTransfer{translate_local(data.dst), stage.base, data.rows, data.row_bytes, data.row_bytes,
                                  data.dst_stride_bytes,     notify};
        if (transport.failed()) throw std::runtime_error("WSE URMA stage cancelled");
        auto event = dma[r.core]->submit(std::nullopt, transfer, stage, [this] {
            transport.wake();
        });
        if (!event) return false;
        ++in_flight;
        r.dma = *event;
        r.phase = Phase::Dma;
        return true;
    }

    void finish_dma(Request &r, uint32_t peer, bool sending) {
        const auto &t = r.packet.transfer;
        if (sending) queue(peer, r.packet, Kind::StageReady);
        else pool.release(r.packet.grant);
        r.cursor += r.packet.grant.bytes;
        if (r.cursor < payload(t)) {
            if (transport.failed()) throw std::runtime_error("WSE URMA stage cancelled");
            // The next Grant confirms this stage. Keep its generation to reject stale grants.
            r.phase = sending ? Phase::AwaitGrant : Phase::Pending;
            return;
        }
        if (sending) {
            r.phase = Phase::AwaitFinal;
            return;
        }
        if (!transport.try_commit()) throw std::runtime_error("WSE URMA commit cancelled");
        queue(peer, r.packet, is_read(t) ? Kind::Done : Kind::Ack);
        if (is_read(t)) finish_ticket(r, peer);
        else r.phase = Phase::Complete;
    }

    bool idle() const {
        if (!pool.empty() || !transport.traffic_empty()) return false;
        for (const auto &lane : peers)
            if (!lane.outgoing.empty() || !lane.incoming.empty() || !lane.requests.empty() || !lane.progress.empty())
                return false;
        return true;
    }

    void progress() noexcept {
        constexpr auto interval = std::chrono::milliseconds(100);
        constexpr auto drain_timeout = std::chrono::seconds(30);
        auto quiesced_at = Clock::time_point::max();
        auto probe = Clock::now() + interval;
        transport.advance(UrmaTransport::Phase::Active);
        try {
            for (;;) {
                const auto stamp = transport.snapshot();
                if (transport.failed()) break;
                if (Clock::now() >= probe) {
                    transport.check_peers();
                    probe = Clock::now() + interval;
                }
                if (quiesced_at != Clock::time_point::max()) {
                    if (transport.all_quiesced()) return;
                    if (Clock::now() >= quiesced_at + drain_timeout)
                        throw std::runtime_error("WSE URMA peer did not confirm quiescence");
                    transport.wait(stamp, probe);
                    continue;
                }
                bool changed = flush();
                changed |= receive();
                changed |= admit();
                changed |= schedule_requests();
                changed |= flush();
                if (stopping.load() && transport.all_retired() && idle()) {
                    transport.check_peers();
                    transport.advance(UrmaTransport::Phase::Quiesced);
                    quiesced_at = Clock::now();
                    continue;
                }
                if (!changed) transport.wait(stamp, probe);
            }
        } catch (const std::exception &error) {
            if (!transport.failed()) std::fprintf(stderr, "WSE URMA Device %u: %s\n", device, error.what());
            transport.cancel();
        }
        try {
            // PEs waiting on ordinary DMA or a barrier cannot observe transport cancellation.
            if (!stopping.load()) cancel_run();
            // No new stage writes can occur after cancellation. All accepted DMA
            // work and remote writers must finish before the backing can be reused.
            for (auto &engine : dma)
                engine->drain_runtime();
            transport.advance(UrmaTransport::Phase::Quiesced);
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

UrmaService::UrmaService() :
    thread_([this] {
        std::unique_lock lock(mutex_);
        for (;;) {
            changed_.wait(lock, [&] {
                return stopping_ || active_;
            });
            if (stopping_) return;
            auto *run = active_;
            lock.unlock();
            run->progress();
            lock.lock();
            active_ = nullptr;
            changed_.notify_all();
        }
    }) {}

UrmaService::~UrmaService() {
    {
        std::lock_guard lock(mutex_);
        if (active_) std::terminate();
        stopping_ = true;
    }
    changed_.notify_all();
    thread_.join();
}

void UrmaService::start(UrmaEngine::State &run) {
    std::lock_guard lock(mutex_);
    if (active_ || stopping_) throw std::logic_error("invalid WSE URMA service dispatch");
    active_ = &run;
    changed_.notify_all();
}

void UrmaService::wait(UrmaEngine::State &run) noexcept {
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [&] {
        return active_ != &run;
    });
}

UrmaEngine::UrmaEngine(
    UrmaService &service, GroupRun &group, uint32_t device, std::vector<UrmaRegion> regions, const SramStorage &storage,
    const DmaEngines &dma, const SchedulerGraphView *graph
) :
    service_(service),
    state_(std::make_unique<State>(group, device, std::move(regions), storage, dma, graph)) {}

UrmaEngine::~UrmaEngine() {
    if (!state_->stopping.load()) cancel();
    if (state_->started) service_.wait(*state_);
}

void UrmaEngine::start(std::function<void()> cancel_run) {
    auto &s = *state_;
    if (s.started || s.stopping.load()) throw std::logic_error("invalid WSE URMA start");
    if (s.transport.failed()) throw std::runtime_error("WSE URMA run cancelled");
    try {
        s.cancel_run = std::move(cancel_run);
        service_.start(s);
        s.started = true;
    } catch (...) {
        cancel();
        throw;
    }
}

void UrmaEngine::cancel() noexcept { state_->transport.cancel(); }

bool UrmaEngine::finish() noexcept {
    auto &s = *state_;
    s.stopping.store(true);
    try {
        if (!s.transport.failed()) {
            {
                std::lock_guard lock(s.mutex);
                for (const auto &ticket : s.tickets)
                    if (ticket.id) throw std::logic_error("unconsumed WSE URMA ticket at retirement");
            }
            s.transport.advance(UrmaTransport::Phase::Retired);
        }
    } catch (const std::exception &e) {
        std::fprintf(stderr, "WSE URMA Device %u drain: %s\n", s.device, e.what());
        cancel();
    }
    if (s.started) service_.wait(s);
    return !s.transport.failed();
}

UrmaPort UrmaEngine::port() {
    return {
        state_.get(),
        [](void *p, uint32_t worker, uint64_t task, const UrmaTransfer &t) {
            return static_cast<State *>(p)->submit(worker, task, t);
        },
        [](void *p, uint32_t worker, UrmaEvent e) {
            return static_cast<State *>(p)->test(worker, e);
        },
        [](void *p, uint32_t worker, UrmaEvent e) {
            static_cast<State *>(p)->wait_source(worker, e);
        },
        [](void *p, uint32_t worker, uint64_t task, uint64_t address, uint32_t threshold) {
            return static_cast<State *>(p)->subscribe(worker, task, address, threshold);
        },
        [](void *p, uint32_t worker, UrmaSubscription sub) {
            return static_cast<State *>(p)->test_notify(worker, sub);
        },
        [](void *p, uint32_t worker, UrmaSubscription sub) {
            static_cast<State *>(p)->wait_notify(worker, sub);
        },
        [](void *p, uint32_t worker) {
            auto &s = *static_cast<State *>(p);
            s.check_worker(worker);
            std::lock_guard lock(s.mutex);
            for (uint32_t i = 0; i < UrmaSlotsPerPe; ++i)
                if (s.tickets[worker * UrmaSlotsPerPe + i].id) return true;
            return false;
        },
        [](void *p) {
            static_cast<State *>(p)->transport.cancel();
        },
        state_->identity,
        [](void *p, uint32_t worker, uint64_t native, uint64_t bytes, bool contiguous, const TensorByteLayout &layout) {
            return static_cast<State *>(p)->local_tensor(worker, native, bytes, contiguous, layout);
        },
        [](void *p, uint32_t target) {
            return static_cast<State *>(p)->peer_rank(target);
        }
    };
}
}  // namespace wse
