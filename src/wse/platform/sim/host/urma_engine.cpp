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
#include "urma_transport.h"
#include "urma_trace.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <deque>
#include <future>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>
#include <unistd.h>

namespace wse {
namespace {
using Clock = UrmaTransport::Clock;
enum class TicketAction { Test, Wait, Release };

uint64_t engine_id() {
    static std::atomic<uint32_t> serial{0};
    return (uint64_t(getpid()) << 32) | ++serial;
}

void check_rows(uint64_t size, uint64_t offset, uint64_t rows, uint64_t width, uint64_t stride) {
    if (offset > size || width > size - offset || (rows > 1 && stride > (size - offset - width) / (rows - 1)))
        throw std::out_of_range("WSE URMA transfer exceeds window");
}

std::vector<UrmaRegistration> validate(
    uint32_t device, uint32_t domain_width, const std::vector<SramAllocation> &allocations,
    const UrmaRegistration *windows, size_t count, MemoryWindow home_gm
) {
    if (!domain_width || !windows || !count || count > UrmaTransport::MaxWindows)
        throw std::invalid_argument("invalid WSE URMA registration count or domain");
    for (size_t i = 0; i < count; ++i) {
        const auto &w = windows[i];
        if (w.core >= allocations.size() || w.core >= MAX_CORE_COUNT || !w.id || !w.generation || !w.bytes ||
            (w.access != UrmaAccess::Read && w.access != UrmaAccess::Write && w.access != UrmaAccess::ReadWrite &&
             w.access != UrmaAccess::Notify))
            throw std::invalid_argument("invalid WSE URMA registration");
        const auto &a = allocations[w.core];
        if (a.owner != w.core || a.device_id != device || !a.base ||
            (w.memory != UrmaMemory::Sram && w.memory != UrmaMemory::Global))
            throw std::invalid_argument("invalid WSE URMA registration owner or memory");
        const auto area = w.memory == UrmaMemory::Global ? home_gm : MemoryWindow{a.base, a.bytes};
        if (!area.base || w.address < area.base || w.bytes > area.bytes ||
            w.address - area.base > area.bytes - w.bytes || w.address > UINT64_MAX - w.bytes)
            throw std::out_of_range("WSE URMA registration outside local application SRAM or home GM");
        if (w.access == UrmaAccess::Notify && (w.memory != UrmaMemory::Sram || w.address % 4 || w.bytes % 4))
            throw std::invalid_argument("WSE URMA notification requires aligned application SRAM");
        for (size_t j = 0; j < i; ++j) {
            const auto &old = windows[j];
            if ((old.core == w.core && old.id == w.id) ||
                (old.address < w.address + w.bytes && w.address < old.address + old.bytes))
                throw std::invalid_argument("duplicate or overlapping WSE URMA registration");
        }
    }
    return {windows, windows + count};
}
}  // namespace

struct UrmaEngine::State {
    struct Ticket {
        uint64_t id{};
        UrmaTransfer transfer{};
        bool complete{};
        uint64_t sequence{};
        uint32_t peer{};
    };

    const uint32_t device, domain_width;
    const uint64_t identity = engine_id();
    const std::vector<UrmaRegistration> windows;
    UrmaTransport transport;
    UrmaTrace trace;
    UrmaSourceMapper map_source;
    // The registration table is immutable for this run. Only progress() uses this cache.
    std::unordered_map<const UrmaTransport::Region *, std::shared_ptr<const std::byte>> sources;
    std::vector<bool> reading;
    std::mutex mutex;
    std::vector<Ticket> tickets;
    std::deque<uint32_t> pending;
    std::array<Ticket *, UrmaTransport::Depth> active{};
    uint64_t next_id = 0;
    std::atomic<bool> stopping{false};
    std::thread service;

    State(
        const std::string &path, const std::vector<int32_t> &devices, uint32_t device, uint32_t domain_width,
        const std::vector<SramAllocation> &allocations, const UrmaRegistration *regions, size_t count,
        UrmaSourceMapper mapper, MemoryWindow home_gm
    ) :
        device(device),
        domain_width(domain_width),
        windows(validate(device, domain_width, allocations, regions, count, home_gm)),
        transport(path, devices, device, windows.data(), count, allocations, home_gm),
        trace(path, identity),
        map_source(std::move(mapper)),
        reading(devices.size()),
        tickets(
            std::count_if(
                allocations.begin(), allocations.end(),
                [device](const auto &a) {
                    return a.device_id == device;
                }
            ) *
            PE_PER_CORE * UrmaSlotsPerPe
        ) {}

    uint64_t local(UrmaWindow key, UrmaAccess access) const {
        if (key.device == device)
            for (const auto &w : windows)
                if (w.core == key.core && w.id == key.id && w.generation == key.generation &&
                    urma_permits(w.access, access) && w.memory == key.memory)
                    return w.address;
        throw std::invalid_argument("invalid WSE URMA local window");
    }

    void check_notify(UrmaWindow key, uint64_t offset, uint32_t value) const {
        if (!value || offset % sizeof(uint32_t) || key.memory != UrmaMemory::Sram)
            throw std::invalid_argument("invalid WSE URMA notification offset or value");
        check_rows(transport.resolve(key, UrmaAccess::Notify).bytes, offset, 1, sizeof(uint32_t), 0);
    }

    void check_transfer(const UrmaTransfer &t) const {
        if ((t.operation != UrmaOperation::Write && t.operation != UrmaOperation::Read) ||
            t.src.device / domain_width == t.dst.device / domain_width || (!t.rows != !t.row_bytes) ||
            (!t.rows && !t.notify.id) || (t.rows && t.row_bytes > UrmaTransport::PayloadBytes / t.rows))
            throw std::invalid_argument("invalid WSE URMA direction or payload size");
        if (t.rows > 1 && t.dst_stride_bytes < t.row_bytes)
            throw std::invalid_argument("WSE URMA destination rows overlap");
        check_rows(
            transport.resolve(t.src, UrmaAccess::Read).bytes, t.src_offset, t.rows, t.row_bytes, t.src_stride_bytes
        );
        check_rows(
            transport.resolve(t.dst, UrmaAccess::Write).bytes, t.dst_offset, t.rows, t.row_bytes, t.dst_stride_bytes
        );
        if (t.notify.id) {
            if (t.notify.device != t.dst.device || t.notify.core != t.dst.core)
                throw std::invalid_argument("WSE URMA notification must belong to destination Core");
            check_notify(t.notify, t.notify_offset, t.notify_value);
        } else if (t.notify_offset || t.notify_value || t.notify.device || t.notify.generation || t.notify.core ||
                   t.notify.memory != UrmaMemory::Sram) {
            throw std::invalid_argument("invalid disabled WSE URMA notification");
        }
    }

    void check_worker(uint32_t worker) const {
        if (worker >= tickets.size() / UrmaSlotsPerPe) throw std::invalid_argument("invalid WSE URMA PE");
        if (transport.failed() || stopping.load()) throw std::runtime_error("WSE URMA run cancelled");
    }

    UrmaEvent submit(uint32_t worker, const UrmaTransfer &t) {
        check_worker(worker);
        check_transfer(t);
        const auto issuer = t.operation == UrmaOperation::Read ? t.dst : t.src;
        if (issuer.device != device || issuer.core != worker / PE_PER_CORE)
            throw std::invalid_argument("WSE URMA local endpoint must belong to the issuing Core");
        const auto peer = transport.index(t.operation == UrmaOperation::Read ? t.src.device : t.dst.device);
        std::lock_guard lock(mutex);
        for (uint32_t i = 0; i < UrmaSlotsPerPe; ++i) {
            const auto slot = worker * UrmaSlotsPerPe + i;
            if (tickets[slot].id) continue;
            if (next_id == UINT64_MAX) throw std::overflow_error("WSE URMA ticket ID exhausted");
            pending.push_back(slot);
            tickets[slot] = {++next_id, t, false, 0, peer};
            trace.transfer("submit", t, next_id, 0);
            transport.wake();
            return {slot, next_id, identity};
        }
        throw std::runtime_error("WSE URMA PE submission slots full");
    }

    bool test(uint32_t worker, UrmaEvent event, TicketAction action = TicketAction::Test) {
        check_worker(worker);
        std::lock_guard lock(mutex);
        if (event.engine != identity || !event.id || event.slot / UrmaSlotsPerPe != worker ||
            tickets[event.slot].id != event.id)
            throw std::logic_error("stale or foreign WSE URMA ticket");
        auto &ticket = tickets[event.slot];
        if (action == TicketAction::Release) {
            if (!ticket.complete) throw std::logic_error("WSE URMA transfer still in flight");
            trace.transfer("release", ticket.transfer, event.id, ticket.sequence);
            ticket.id = 0;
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
            if (Clock::now() >= deadline) {
                on_timeout();
                cancel();
                throw std::runtime_error("WSE URMA wait timed out");
            }
            transport.wait(stamp, deadline);
        }
    }

    void wait_notify(uint32_t worker, UrmaWindow key, uint64_t offset, uint32_t expected, uint32_t timeout_ms) {
        check_worker(worker);
        if (key.core != worker / PE_PER_CORE) throw std::invalid_argument("foreign WSE URMA notify Core");
        check_notify(key, offset, expected);
        const auto *word = reinterpret_cast<const uint32_t *>(local(key, UrmaAccess::Notify) + offset);
        uint32_t observed = 0;
        until(
            [&] {
                observed = __atomic_load_n(word, __ATOMIC_ACQUIRE);
                if (observed > expected) throw std::runtime_error("missed WSE URMA notification epoch");
                return observed == expected;
            },
            timeout_ms,
            [&] {
                trace.timeout(worker, key, offset, expected, observed);
            }
        );
        trace.consume(key, offset, expected, worker);
    }

    const std::byte *source(UrmaWindow key) {
        const auto &region = transport.resolve(key, UrmaAccess::Read);
        auto &view = sources[&region];
        if (!view) {
            const int32_t core = key.memory == UrmaMemory::Global ? GLOBAL_MEMORY : static_cast<int32_t>(key.core);
            view = map_source(key.device, core, region.source_offset, region.bytes);
            if (!view) throw std::runtime_error("missing WSE URMA source mapping");
        }
        return view.get();
    }

    void deliver(const UrmaTransfer &t, uint64_t sequence) {
        auto *dst = reinterpret_cast<std::byte *>(local(t.dst, UrmaAccess::Write) + t.dst_offset);
        uint32_t *word = nullptr;
        if (t.notify.id) {
            word = reinterpret_cast<uint32_t *>(local(t.notify, UrmaAccess::Notify) + t.notify_offset);
            if (__atomic_load_n(word, __ATOMIC_ACQUIRE) >= t.notify_value)
                throw std::runtime_error("duplicate or stale WSE URMA notification epoch");
        }
        if (t.rows) {
            const auto *src = source(t.src) + t.src_offset;
            for (uint64_t row = 0; row < t.rows; ++row)
                std::memcpy(dst + row * t.dst_stride_bytes, src + row * t.src_stride_bytes, t.row_bytes);
        }
        trace.transfer("rx_write", t, 0, sequence);
        if (word) {
            const auto ready = trace.now();
            __atomic_store_n(word, t.notify_value, __ATOMIC_RELEASE);
            trace.transfer("notify", t, 0, sequence, ready);
        }
    }

    void transmit() {
        for (uint32_t i = 0; i < active.size(); ++i) {
            auto &ticket = active[i];
            if (ticket) {
                if (!transport.acknowledged(i)) continue;
                if (ticket->transfer.operation == UrmaOperation::Read) {
                    deliver(ticket->transfer, ticket->sequence);
                    trace.transfer("commit", ticket->transfer, 0, ticket->sequence);
                    reading[ticket->peer] = false;
                }
                {
                    std::lock_guard lock(mutex);
                    ticket->complete = true;
                    ticket = nullptr;
                }
                transport.wake();
            }
            {
                std::lock_guard lock(mutex);
                // A Read grant is not a snapshot. Hold later requests to that peer
                // until the destination has finished reading its source.
                const auto next = std::find_if(pending.begin(), pending.end(), [&](uint32_t slot) {
                    return !reading[tickets[slot].peer];
                });
                if (next == pending.end()) continue;
                ticket = &tickets[*next];
                pending.erase(next);
            }
            auto &packet = transport.outgoing(i);
            const auto &t = ticket->transfer;
            packet.transfer = t;
            if (t.operation == UrmaOperation::Read) reading[ticket->peer] = true;
            const auto posted = trace.now();
            transport.publish(i);
            ticket->sequence = packet.sequence;
            trace.transfer("ipc_ready", t, ticket->id, ticket->sequence, posted);
        }
    }

    void receive(uint32_t peer, UrmaTransport::Packet &packet) {
        // Keep the descriptor for tracing. Commit allows the issuer to reuse the slot.
        const auto t = packet.transfer;
        const auto sequence = packet.sequence;
        check_transfer(t);
        const bool read = t.operation == UrmaOperation::Read;
        const auto requester = read ? t.dst : t.src;
        const auto target = read ? t.src : t.dst;
        if (target.device != device || transport.index(requester.device) != peer)
            throw std::invalid_argument("WSE URMA packet endpoint mismatch");
        if (read) {
            // Acknowledge the registered source only after earlier operations from this peer.
            trace.transfer("read_response", t, 0, sequence);
            transport.commit(peer, packet);
        } else {
            deliver(t, sequence);
            const auto committed = trace.now();
            transport.commit(peer, packet);
            trace.transfer("commit", t, 0, sequence, committed);
        }
    }

    void cancel() noexcept {
        const bool failed = transport.failed();
        transport.cancel();
        if (!failed) trace.cancel(device);
    }

    void progress() noexcept {
        constexpr auto interval = std::chrono::milliseconds(100);
        auto probe = Clock::now() + interval;
        try {
            for (;;) {
                const auto stamp = transport.snapshot();
                if (transport.failed() || (stopping.load() && transport.drained())) return;
                if (Clock::now() >= probe) {
                    transport.check_peers();
                    probe = Clock::now() + interval;
                }
                transmit();
                for (uint32_t i = 0; i < transport.size(); ++i)
                    if (auto *packet = transport.incoming(i)) receive(i, *packet);
                transport.wait(stamp, probe);
            }
        } catch (const std::exception &error) {
            if (!transport.failed()) std::fprintf(stderr, "WSE URMA device %u: %s\n", device, error.what());
            cancel();
        }
    }
};

UrmaEngine::UrmaEngine(
    const std::string &path, const std::vector<int32_t> &devices, uint32_t device, uint32_t domain_width,
    const std::vector<SramAllocation> &allocations, const UrmaRegistration *windows, size_t count,
    UrmaSourceMapper map_source, MemoryWindow home_gm
) :
    state_(
        std::make_unique<State>(
            path, devices, device, domain_width, allocations, windows, count, std::move(map_source), home_gm
        )
    ) {}

UrmaEngine::~UrmaEngine() {
    if (!state_->stopping.load()) cancel();
    if (state_->service.joinable()) state_->service.join();
}

void UrmaEngine::start(const std::function<void()> &await_group) {
    auto &s = *state_;
    if (s.service.joinable() || s.stopping.load()) throw std::logic_error("invalid WSE URMA start");
    if (s.transport.failed()) throw std::runtime_error("WSE URMA run cancelled");
    std::promise<bool> initialized;
    s.service = std::thread([&s, ready = initialized.get_future()]() mutable {
        if (ready.get()) s.progress();
    });
    try {
        if (await_group) await_group();
    } catch (...) {
        initialized.set_value(false);
        throw;
    }
    s.transport.detach();
    for (const auto &w : s.windows)
        if (w.access == UrmaAccess::Notify) std::memset(reinterpret_cast<void *>(w.address), 0, w.bytes);
    initialized.set_value(true);
}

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
        std::fprintf(stderr, "WSE URMA device %u drain: %s\n", s.device, e.what());
        cancel();
    }
    if (s.service.joinable()) s.service.join();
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
        [](void *p, uint32_t worker, UrmaWindow w, uint64_t offset, uint32_t value, uint32_t ms) {
            static_cast<State *>(p)->wait_notify(worker, w, offset, value, ms);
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
            static_cast<State *>(p)->cancel();
        }
    };
}
}  // namespace wse
