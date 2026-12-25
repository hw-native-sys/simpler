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
#include "sram_storage.h"
#include "urma_transport.h"
#include "wse/pe_identity.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <unistd.h>

namespace wse {
namespace {
using Clock = UrmaTransport::Clock;
uint64_t engine_id() {
    static std::atomic<uint32_t> serial{0};
    return (uint64_t(getpid()) << 32) | ++serial;
}

}  // namespace

struct UrmaEngine::State {
    struct Ticket {
        uint64_t id{};
        DmaTransfer transfer{};
        bool complete{};
    };
    struct Peer {
        MemoryWindow window{};
        std::deque<uint32_t> queue;
        DmaEvent active{};
    };
    const uint32_t device;
    const uint64_t identity = engine_id();
    const MemoryWindow registration, batcher, gm;
    std::vector<MemoryWindow> sram;
    UrmaTransport transport;
    SramStorage &storage;
    const DmaEngines &dma;
    std::mutex mutex;
    std::vector<Ticket> tickets;
    std::vector<Peer> peers;
    uint64_t next_id = 0;
    std::atomic<bool> stopping{false};
    std::function<void()> cancel_run;

    State(GroupRun &group, uint32_t device, MemoryWindow registration, SramStorage &storage, const DmaEngines &dma) :
        device(device),
        registration(registration),
        batcher(storage.batcher_window()),
        gm(storage.window(GLOBAL_MEMORY)),
        transport(group, registration.bytes ? registration.base - batcher.base : 0, registration.bytes),
        storage(storage),
        dma(dma) {
        if (!registration.bytes) return;
        tickets.resize(dma.size() * DmaEngine::RuntimeSlots);
        peers.resize(transport.size());
        for (uint32_t i = 0; i < dma.size(); ++i)
            sram.push_back(storage.window(i));
    }

    // A sparse group retires together, including ranks without a local window.
    bool any_registered() const {
        for (uint32_t rank = 0; rank < transport.size(); ++rank)
            if (transport.has_window(rank)) return true;
        return false;
    }

    DmaTransfer resolve(uint32_t core, const detail::UrmaRequest &t) {
        if (t.peer_rank >= transport.size() || t.peer_rank == transport.rank())
            throw std::invalid_argument("invalid WSE URMA peer rank");
        if (!t.rows || !t.row_bytes || (t.rows > 1 && t.dst_stride_bytes < t.row_bytes))
            throw std::invalid_argument("invalid WSE URMA transfer shape");

        const bool read = t.operation == UrmaOperation::Read;
        const auto mirror = read ? t.src : t.dst;
        const auto stride = read ? t.src_stride_bytes : t.dst_stride_bytes;
        if (!fits_dma_window(registration, mirror, t.rows, t.row_bytes, stride))
            throw std::out_of_range("WSE URMA mirror exceeds win_buffer");
        auto &peer = peers[t.peer_rank].window;
        if (!peer.bytes && transport.has_window(t.peer_rank))
            peer = transport.peer_window(t.peer_rank, storage.peer_batcher_window(transport.device(t.peer_rank)));
        const auto offset = mirror - registration.base;
        if (!fits_dma_rows(peer.bytes, offset, t.rows, t.row_bytes, stride))
            throw std::out_of_range("WSE URMA transfer exceeds peer win_buffer");

        const auto local = read ? t.dst : t.src;
        const auto pitch = read ? t.dst_stride_bytes : t.src_stride_bytes;
        if (!fits_dma_window(sram[core], local, t.rows, t.row_bytes, pitch) &&
            !fits_dma_window(gm, local, t.rows, t.row_bytes, pitch) &&
            !fits_dma_window(batcher, local, t.rows, t.row_bytes, pitch)) {
            throw std::out_of_range("invalid WSE URMA local operand");
        }
        const auto remote = peer.base + offset;
        return {read ? local : remote, read ? remote : local, t.rows,
                t.row_bytes,           t.src_stride_bytes,    t.dst_stride_bytes};
    }

    void check_running() const {
        if (transport.failed() || stopping.load()) throw std::runtime_error("WSE URMA run cancelled");
    }

    void check_worker(uint32_t worker) const {
        if (worker >= dma.size() * PE_PER_CORE) throw std::invalid_argument("invalid WSE URMA PE");
        check_running();
    }

    UrmaEvent submit(uint32_t worker, const detail::UrmaRequest &t) {
        check_worker(worker);
        check_dma_pe(worker / PE_PER_CORE, worker % PE_PER_CORE);
        check_sram_reads();
        std::lock_guard lock(mutex);
        check_running();
        const auto transfer = resolve(worker / PE_PER_CORE, t);
        for (uint32_t i = 0; i < UrmaSlotsPerPe; ++i) {
            const auto slot = worker * UrmaSlotsPerPe + i;
            if (tickets[slot].id) continue;
            peers[t.peer_rank].queue.push_back(slot);
            tickets[slot] = {++next_id, transfer};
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

    void wait_source(uint32_t worker, UrmaEvent event) {
        for (;;) {
            const auto stamp = transport.snapshot();
            if (test(worker, event, true)) return;
            transport.wait(stamp);
        }
    }

    // Only the head of each peer queue can own a DMA. A completed ticket stays
    // with its PE until wait_source, but no longer blocks that peer's queue.
    bool progress_queues() {
        std::lock_guard lock(mutex);
        bool idle = true;
        for (auto &peer : peers) {
            if (peer.queue.empty()) continue;
            const auto slot = peer.queue.front();
            auto &engine = dma[slot / DmaEngine::RuntimeSlots];
            if (peer.active.id && engine->try_reap(peer.active)) {
                peer.active = {};
                peer.queue.pop_front();
                tickets[slot].complete = true;
                transport.wake();
            } else if (!peer.active.id && !transport.failed()) {
                peer.active = engine->submit_urma(slot % DmaEngine::RuntimeSlots, tickets[slot].transfer, [this] {
                    transport.wake();
                });
            }
            if (!peer.queue.empty()) idle = false;
        }
        return idle;
    }

    static constexpr auto interval = std::chrono::milliseconds(100);
    static constexpr auto drain_timeout = std::chrono::seconds(30);

    void progress() noexcept {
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
                const bool idle = progress_queues();
                if (stopping.load() && transport.all_retired() && idle) {
                    transport.check_peers();
                    transport.advance(UrmaTransport::Phase::Quiesced);
                    quiesced_at = Clock::now();
                    continue;
                }
                transport.wait(stamp, probe);
            }
        } catch (const std::exception &error) {
            if (!transport.failed()) std::fprintf(stderr, "WSE URMA Device %u: %s\n", device, error.what());
            transport.cancel();
        }
        // PEs waiting on ordinary DMA or a barrier cannot observe transport cancellation.
        if (!stopping.load()) cancel_run();
        // In-flight DMA must finish before any rank can reuse its window.
        for (auto &engine : dma)
            engine->drain_runtime();
        transport.advance(UrmaTransport::Phase::Quiesced);
    }

    // A rank can roll back after publishing readiness but before starting its own service.
    // Other ranks may already have issued DMA against its window.
    void await_cancelled_peers() const noexcept {
        try {
            const auto deadline = Clock::now() + drain_timeout;
            for (;;) {
                const auto stamp = transport.snapshot();
                if (transport.all_quiesced()) return;
                if (Clock::now() >= deadline)
                    throw std::runtime_error("WSE URMA peer failed to drain; terminate Device context");
                transport.wait(stamp, std::min(deadline, Clock::now() + interval), true);
            }
        } catch (const std::exception &error) {
            std::fprintf(stderr, "WSE URMA Device %u: unable to drain: %s\n", device, error.what());
            // Drain is a required backend contract; never publish false quiescence.
            std::terminate();
        }
    }
};

UrmaEngine::UrmaEngine() :
    thread_([this] {
        std::unique_lock lock(mutex_);
        for (;;) {
            changed_.wait(lock, [&] {
                return stopping_ || active_;
            });
            if (stopping_) return;
            lock.unlock();
            state_->progress();
            lock.lock();
            active_ = false;
            changed_.notify_all();
        }
    }) {}

UrmaEngine::~UrmaEngine() {
    unbind();
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
    }
    changed_.notify_all();
    thread_.join();
}

void UrmaEngine::bind(
    GroupRun &group, uint32_t device, MemoryWindow registration, SramStorage &storage, const DmaEngines &dma
) {
    if (state_) throw std::logic_error("WSE URMA already bound");
    state_ = std::make_unique<State>(group, device, registration, storage, dma);
}

void UrmaEngine::unbind() noexcept {
    if (state_ && !state_->stopping.load()) {
        cancel();
        finish();
    }
    state_.reset();
}

void UrmaEngine::start(std::function<void()> cancel_run) {
    std::lock_guard lock(mutex_);
    auto &s = *state_;
    if (active_ || s.stopping.load()) throw std::logic_error("invalid WSE URMA start");
    if (s.transport.failed()) throw std::runtime_error("WSE URMA run cancelled");
    if (!s.any_registered()) return;
    s.cancel_run = std::move(cancel_run);
    active_ = true;
    changed_.notify_all();
}

void UrmaEngine::cancel() noexcept { state_->transport.cancel(); }

bool UrmaEngine::finish() noexcept {
    auto &s = *state_;
    s.stopping.store(true);
    std::unique_lock lock(mutex_);
    if (active_ && !s.transport.failed()) s.transport.advance(UrmaTransport::Phase::Retired);
    changed_.wait(lock, [&] {
        return !active_;
    });
    if (!s.transport.failed()) return true;
    s.await_cancelled_peers();
    return false;
}

UrmaPort UrmaEngine::port() {
    return {
        state_.get(),
        [](void *p, uint32_t worker, const detail::UrmaRequest &t) {
            return static_cast<State *>(p)->submit(worker, t);
        },
        [](void *p, uint32_t worker, UrmaEvent e) {
            return static_cast<State *>(p)->test(worker, e);
        },
        [](void *p, uint32_t worker, UrmaEvent e) {
            static_cast<State *>(p)->wait_source(worker, e);
        },
        [](void *p, uint32_t worker) {
            auto &s = *static_cast<State *>(p);
            if (s.tickets.empty()) return false;
            s.check_worker(worker);
            // Only this PE writes its ticket IDs. The service sets complete separately.
            for (uint32_t i = 0; i < UrmaSlotsPerPe; ++i)
                if (s.tickets[worker * UrmaSlotsPerPe + i].id) return true;
            return false;
        },
        [](void *p) {
            static_cast<State *>(p)->transport.cancel();
        }
    };
}
}  // namespace wse
