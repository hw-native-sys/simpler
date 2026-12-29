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

#include <algorithm>
#include <array>
#include <cerrno>
#include <sys/mman.h>
#include <system_error>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <future>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#ifdef __linux__
static thread_local bool fail_mapping = false;
static std::atomic<wse::UrmaEngine *> cancel_on_rx_write{nullptr};
extern "C" void *__real_mmap(void *, size_t, int, int, int, off_t);
extern "C" void *__wrap_mmap(void *address, size_t length, int protection, int flags, int fd, off_t offset) {
    if (fail_mapping && (flags & MAP_SHARED) && fd >= 0) {
        fail_mapping = false;
        errno = ENOMEM;
        return MAP_FAILED;
    }
    return __real_mmap(address, length, protection, flags, fd, offset);
}
extern "C" ssize_t __real_write(int, const void *, size_t);
extern "C" ssize_t __wrap_write(int fd, const void *buffer, size_t length) {
    auto result = __real_write(fd, buffer, length);
    if (cancel_on_rx_write.load() &&
        std::string_view(static_cast<const char *>(buffer), length).find("\"event\":\"rx_write\"") !=
            std::string_view::npos) {
        if (auto *engine = cancel_on_rx_write.exchange(nullptr)) engine->cancel();
    }
    return result;
}
#endif

using namespace wse;
using namespace std::chrono_literals;

constexpr uint64_t SRAM = 0x1000, SRAM1 = 0x100000, GM = 0x200000;
constexpr uint64_t NotifyOffset = 1984;
constexpr uint32_t Timeout = 4000;
constexpr size_t MemoryBytes = 512 * 1024;

uint64_t addr(uint32_t device, uint64_t low) { return global_address(device, low); }

template <class F>
void rejected(F check) {
    bool threw = false;
    try {
        check();
    } catch (const std::exception &) {
        threw = true;
    }
    assert(threw);
}

template <class F>
void until(F check) {
    auto deadline = std::chrono::steady_clock::now() + 4s;
    while (!check()) {
        assert(std::chrono::steady_clock::now() < deadline);
        std::this_thread::sleep_for(1ms);
    }
}

// Test scenario coordinates use Device+logical offsets for legibility.
// Device::post converts the fixture to the public rank + owning-Device L2 contract.
struct Scenario {
    uint64_t src_addr, dst_addr;
    uint64_t rows, row_bytes, src_stride_bytes, dst_stride_bytes;
    uint64_t notify_addr = 0;
    uint32_t notify_value = 0;
    UrmaOperation operation = UrmaOperation::Write;
};

struct Device {
    const uint32_t id;
    const size_t pool_bytes;
    alignas(128) std::array<uint8_t, MemoryBytes> sram{}, sram1{}, gm{}, batcher{};
    std::atomic<unsigned> maps{0}, dma_count{0}, dma_entered{0}, full_size_checks{0};
    std::thread::id map_thread, dma_thread;
    std::atomic<bool> paused{false};
    std::mutex pause_mutex;
    std::condition_variable pause_cv;
    uint64_t next_event = 0;
    std::optional<std::future<void>> pending;
    UrmaService service;
    std::unique_ptr<UrmaEngine> engine;
    UrmaPort port{};
    std::vector<int32_t> ranks;

    explicit Device(uint32_t device, size_t bytes = MemoryBytes) :
        id(device),
        pool_bytes(bytes) {}

    MemoryWindow pool() { return {reinterpret_cast<uint64_t>(batcher.data()), pool_bytes}; }
    void pause() { paused.store(true); }
    void resume() {
        {
            std::lock_guard lock(pause_mutex);
            paused.store(false);
        }
        pause_cv.notify_all();
    }
    uint32_t epoch(size_t offset = NotifyOffset) {
        return __atomic_load_n(reinterpret_cast<uint32_t *>(sram.data() + offset), __ATOMIC_ACQUIRE);
    }
    void set_epoch(uint32_t value, size_t offset = NotifyOffset) {
        __atomic_store_n(reinterpret_cast<uint32_t *>(sram.data() + offset), value, __ATOMIC_RELEASE);
    }
    void bind(
        const std::string &path, const std::vector<int32_t> &topology, const std::map<uint32_t, Device *> &peers,
        bool protect = false, uint32_t cores = 1, bool allow_out_source = false
    ) {
        ranks = topology;
        const auto native_sram = reinterpret_cast<uint64_t>(sram.data());
        const auto native_sram1 = reinterpret_cast<uint64_t>(sram1.data());
        const auto native_gm = reinterpret_cast<uint64_t>(gm.data());
        std::vector<UrmaRegion> regions{{0, SRAM, native_sram, sram.size()}, {GLOBAL_MEMORY, GM, native_gm, gm.size()}};
        if (cores > 1) regions.push_back({1, SRAM1, native_sram1, sram1.size()});
        UrmaDmaPort dma{
            [this](const DmaTransfer &t) -> std::optional<DmaEvent> {
                if (pending) return {};
                assert(t.src >= pool().base && t.src - pool().base < pool().bytes);
                assert(t.src_stride_bytes == t.row_bytes && !t.notify_address);
                assert(t.rows * t.row_bytes <= pool().bytes - (t.src - pool().base));
                ++dma_count;
                dma_thread = std::this_thread::get_id();
                pending.emplace(std::async(std::launch::async, [this, t] {
                    ++dma_entered;
                    {
                        std::unique_lock lock(pause_mutex);
                        pause_cv.wait(lock, [&] {
                            return !paused.load();
                        });
                    }
                    for (size_t row = 0; row < t.rows; ++row)
                        std::memcpy(
                            reinterpret_cast<void *>(t.dst + row * t.dst_stride_bytes),
                            reinterpret_cast<void *>(t.src + row * t.src_stride_bytes), t.row_bytes
                        );
                    engine->wake();
                }));
                return DmaEvent{0, ++next_event, reinterpret_cast<uintptr_t>(this)};
            },
            [this](DmaEvent e) {
                assert(pending && e.id == next_event && e.engine == reinterpret_cast<uintptr_t>(this));
                return pending->wait_for(0ms) == std::future_status::ready;
            },
            [this](DmaEvent e) {
                assert(pending && e.id == next_event);
                pending->get();
                pending.reset();
            },
            [this] {
                if (pending) {
                    pending->get();
                    pending.reset();
                }
            }
        };
        engine = std::make_unique<UrmaEngine>(
            service, path, topology, id, cores, regions, pool(),
            [this, peers](uint32_t remote) {
                map_thread = std::this_thread::get_id();
                ++maps;
                return peers.at(remote)->pool();
            },
            std::move(dma),
            [this, native_sram, native_sram1, native_gm, protect, allow_out_source](
                uint64_t a, uint64_t rows, uint64_t width, uint64_t stride, bool write, bool notify, bool local_source
            ) {
                if (write && width == pool_bytes) ++full_size_checks;
                const auto end = a + (rows - 1) * stride + width;
                for (auto native : {native_sram, native_sram1}) {
                    if (a < native || end > native + MemoryBytes) continue;
                    if (!protect) return;
                    const auto offset = a - native;
                    const auto limit = end - native;
                    if (notify ? offset >= NotifyOffset && limit <= 2048 :
                        write  ? offset >= 1024 && limit <= NotifyOffset :
                                 limit <= 1024 ||
                                    (allow_out_source && local_source && offset >= 1024 && limit <= NotifyOffset))
                        return;
                }
                if (!notify && a >= native_gm && end <= native_gm + MemoryBytes) return;
                throw std::invalid_argument("outside ordinary binding");
            }
        );
        port = engine->port();
    }
    void select(const std::vector<int32_t> &participants) {
        ranks = participants;
        engine->set_participants(participants);
    }
    uint64_t native(uint64_t low) {
        if (low >= SRAM && low - SRAM < MemoryBytes) return reinterpret_cast<uint64_t>(sram.data()) + low - SRAM;
        if (low >= SRAM1 && low - SRAM1 < MemoryBytes) return reinterpret_cast<uint64_t>(sram1.data()) + low - SRAM1;
        if (low >= GM && low - GM < MemoryBytes) return reinterpret_cast<uint64_t>(gm.data()) + low - GM;
        return 0;
    }
    UrmaEvent post_public(const UrmaTransfer &t, uint32_t worker = 0) { return port.submit(port.engine, worker, t); }
    UrmaTransfer request(const Scenario &t) {
        const bool read = t.operation == UrmaOperation::Read;
        const auto peer = global_device(read ? t.src_addr : t.dst_addr);
        const auto rank = std::find(ranks.begin(), ranks.end(), peer);
        const auto local_address = read ? t.dst_addr : t.src_addr;
        const auto local = global_device(local_address) == id ? global_l2_address(local_address) : 0;
        return {
            read ? global_l2_address(t.src_addr) : local,
            read ? local : global_l2_address(t.dst_addr),
            rank == ranks.end() ? UINT32_MAX : static_cast<uint32_t>(rank - ranks.begin()),
            t.rows,
            t.row_bytes,
            t.src_stride_bytes,
            t.dst_stride_bytes,
            global_l2_address(t.notify_addr),
            t.notify_value,
            t.operation
        };
    }
    UrmaEvent post(const Scenario &t, uint32_t worker = 0) { return post_public(request(t), worker); }
    bool test(UrmaEvent event, uint32_t worker = 0) { return port.test(port.engine, worker, event); }
    void wait(UrmaEvent event, uint32_t worker = 0, uint32_t timeout = Timeout) {
        port.wait(port.engine, worker, event, timeout);
    }
    void release(UrmaEvent event, uint32_t worker = 0) { port.release(port.engine, worker, event); }
    void complete(UrmaEvent event, uint32_t worker = 0) {
        wait(event, worker);
        release(event, worker);
    }
    void notice(uint32_t value, size_t offset = NotifyOffset, uint32_t timeout = Timeout) {
        port.wait_notify(port.engine, 0, SRAM + offset, value, timeout);
    }
};

struct Pair {
    std::unique_ptr<Device> a, b;
    Pair(
        const std::string &path, size_t pool = MemoryBytes, bool protect = false, uint32_t aid = 3, uint32_t bid = 7,
        uint32_t cores = 1, bool allow_out_source = false
    ) :
        a(std::make_unique<Device>(aid, pool)),
        b(std::make_unique<Device>(bid, pool)) {
        std::vector<int32_t> ids{static_cast<int32_t>(aid), static_cast<int32_t>(bid)};
        std::map<uint32_t, Device *> peers{{aid, a.get()}, {bid, b.get()}};
        a->bind(path, ids, peers, protect, cores, allow_out_source);
        b->bind(path, ids, peers, protect, cores, allow_out_source);
    }
    void start() {
        a->engine->start();
        b->engine->start();
    }
    void finish(bool success = true) {
        auto wait_a = std::async(std::launch::async, [&] {
            return a->engine->finish();
        });
        assert(b->engine->finish() == success);
        assert(wait_a.get() == success);
    }
};

Scenario strided(uint32_t epoch = 1, size_t dst_offset = 1032, size_t notify_offset = NotifyOffset) {
    return {addr(3, SRAM + 4), addr(7, SRAM + dst_offset), 3, 12, 20, 24, addr(7, SRAM + notify_offset), epoch};
}

void exchange(const std::string &path) {
    Pair pair(path, 512, true);
    auto &a = *pair.a;
    auto &b = *pair.b;
    for (size_t i = 0; i < 1024; ++i)
        a.sram[i] = uint8_t(i + 1);
    b.sram.fill(0x5a);
    b.set_epoch(0);
    b.set_epoch(0, NotifyOffset + 4);
    b.pause();
    a.engine->start();

    auto t = strided();
    auto first = a.post(t);
    auto second = a.post(strided(2, 1160, NotifyOffset + 4));
    rejected([&] {
        a.post(t);
    });
    rejected([&] {
        a.test(first, 1);
    });
    rejected([&] {
        b.test(first);
    });
    rejected([&] {
        a.release(first);
    });
    assert(a.port.has_tickets(a.port.engine, 0));
    b.engine->start();
    until([&] {
        return b.dma_entered.load() == 1;
    });
    assert(!a.test(first) && !a.test(second));
    assert(b.epoch() == 0 && b.sram[1032] == 0x5a);
    b.resume();
    b.notice(1);
    a.complete(first);
    a.complete(second);
    b.notice(2, NotifyOffset + 4);
    for (size_t dest : {1032, 1160}) {
        for (size_t row = 0; row < 3; ++row) {
            assert(!std::memcmp(b.sram.data() + dest + row * 24, a.sram.data() + 4 + row * 20, 12));
            assert(b.sram[dest + row * 24 + 12] == 0x5a);
        }
    }
    rejected([&] {
        a.test(first);
    });
    rejected([&] {
        b.notice(1, NotifyOffset + 4);
    });
    assert(!a.port.has_tickets(a.port.engine, 0));

    // A pure notification must not map Batcher or submit an internal DMA.
    t.rows = t.row_bytes = 0;
    t.notify_value = 3;
    a.complete(a.post(t));
    b.notice(3);
    t.operation = UrmaOperation::Read;
    t.notify_value = 4;
    b.complete(b.post(t));
    b.notice(4);
    assert(a.maps == 2 && b.maps == 0 && b.dma_count == 2 && a.dma_count == 0);
    t = strided();
    t.notify_addr = t.notify_value = 0;
    a.complete(a.post(t));
    assert(b.dma_count == 3);
    pair.finish();
}

void mixtures(const std::string &path) {
    Pair pair(path, 256 * 1024, false, 0x8000, 0xffff);
    auto &a = *pair.a;
    auto &b = *pair.b;
    pair.start();
    for (auto operation : {UrmaOperation::Read, UrmaOperation::Write}) {
        for (uint64_t s : {GM, SRAM})
            for (uint64_t d : {GM, SRAM}) {
                auto &source = s == GM ? a.gm : a.sram;
                auto &destination = d == GM ? b.gm : b.sram;
                for (size_t i = 0; i < 512; ++i)
                    source[i] = uint8_t(i * 17 + 3);
                destination.fill(0x7b);
                b.set_epoch(0);
                Scenario t{addr(a.id, s + 1), addr(b.id, d + 128), 3, 128, 0, 256, addr(b.id, SRAM + NotifyOffset), 1,
                           operation};
                Device &issuer = operation == UrmaOperation::Read ? b : a;
                issuer.complete(issuer.post(t));
                b.notice(1);
                for (size_t row = 0; row < 3; ++row) {
                    assert(!std::memcmp(destination.data() + 128 + row * 256, source.data() + 1, 128));
                    assert(destination[256 + row * 256] == 0x7b);
                }
            }
    }
    // Maximum payload, wide strided GM, then reuse the freed pool.
    for (size_t i = 0; i < a.gm.size(); ++i)
        a.gm[i] = uint8_t(i / 33);
    Scenario t{addr(a.id, GM), addr(b.id, GM), 1024, 256, 512, 512};
    a.complete(a.post(t));
    for (size_t row = 0; row < 1024; ++row)
        assert(!std::memcmp(a.gm.data() + 512 * row, b.gm.data() + 512 * row, 256));
    t.operation = UrmaOperation::Read;
    b.complete(b.post(t));
    assert(a.maps == 10 && b.maps == 0 && b.dma_count == 10);
    pair.finish();
}

void backpressure(const std::string &path) {
    Pair pair(path, 128, false, 3, 7, 2);
    auto &a = *pair.a;
    auto &b = *pair.b;
    a.engine->start();
    for (size_t i = 0; i < 2048; ++i)
        a.gm[i] = uint8_t(i / 8);
    std::array<UrmaEvent, 2 * PE_PER_CORE * UrmaSlotsPerPe> events{};
    static_assert(events.size() > UrmaTransport::Depth);
    for (size_t i = 0; i < events.size(); ++i) {
        Scenario t{addr(3, GM + i * 128), addr(7, GM + i * 128), 1, 128, 128, 128};
        events[i] = a.post(t, i / UrmaSlotsPerPe);
    }
    b.engine->start();
    for (size_t i = 0; i < events.size(); ++i)
        a.complete(events[i], i / UrmaSlotsPerPe);
    assert(!std::memcmp(a.gm.data(), b.gm.data(), events.size() * 128));
    // Transfer greater than the pool must fail rather than wait for unavailable space.
    Scenario oversized{addr(3, GM), addr(7, GM), 1, 129, 129, 129, 0, 0, UrmaOperation::Read};
    rejected([&] {
        b.post(oversized);
    });
    pair.finish();
}

void variable_grants(const std::string &path) {
    Pair pair(path, 384);
    auto &a = *pair.a;
    auto &b = *pair.b;
    for (size_t i = 0; i < 1024; ++i)
        a.gm[i] = uint8_t(i * 13 + 7);
    b.pause();
    pair.start();
    Scenario t1{addr(3, GM), addr(7, GM), 1, 1, 0, 0};
    Scenario t2{addr(3, GM + 128), addr(7, GM + 128), 1, 129, 0, 0};
    Scenario t3{addr(3, GM + 512), addr(7, GM + 512), 1, 255, 0, 0};
    auto e1 = a.post(t1);
    auto e2 = a.post(t2);
    auto e3 = a.post(t3, 1);
    until([&] {
        return a.maps == 2 && b.dma_entered == 1;
    });
    assert(!a.test(e1) && !a.test(e2) && !a.test(e3, 1));
    // Batcher is full: one aligned 128B grant plus one aligned 256B grant.
    // The third 256B grant waits until a contiguous interval is available.
    b.resume();
    a.complete(e1);
    a.complete(e2);
    a.complete(e3, 1);
    assert(a.maps == 3);
    for (const auto &t : {t1, t2, t3})
        assert(!std::memcmp(
            a.gm.data() + global_l2_address(t.src_addr) - GM, b.gm.data() + global_l2_address(t.dst_addr) - GM,
            t.row_bytes
        ));
    // A 384B request demonstrates both prior allocations and their padding
    // were reclaimed and coalesced back into the complete pool.
    Scenario full{addr(3, GM), addr(7, GM), 1, 384, 0, 0};
    a.complete(a.post(full));
    assert(!std::memcmp(a.gm.data(), b.gm.data(), 384));
    pair.finish();
}

void allocation_fairness(const std::string &path) {
    constexpr size_t Capacity = 2048;
    auto a = std::make_unique<Device>(3, Capacity), b = std::make_unique<Device>(7, Capacity),
         c = std::make_unique<Device>(9, Capacity);
    const std::vector<int32_t> ids{3, 7, 9};
    const std::map<uint32_t, Device *> peers{{3, a.get()}, {7, b.get()}, {9, c.get()}};
    for (auto *d : {a.get(), b.get(), c.get()})
        d->bind(path, ids, peers, false, 2);
    for (auto *d : {a.get(), b.get(), c.get()})
        d->engine->start();
    b->pause();
    a->gm.fill(0x17);
    c->gm.fill(0x23);
    Scenario first{addr(3, GM), addr(7, GM), 1, 128, 0, 0};
    Scenario large{addr(3, GM + 4096), addr(7, GM + 4096), 1, Capacity, 0, 0};
    auto occupied = a->post(first);
    until([&] {
        return b->dma_entered == 1;
    });
    auto waiting = a->post(large);
    until([&] {
        return b->full_size_checks.load() >= 1;
    });
    std::array<UrmaEvent, UrmaTransport::Depth + 2> younger{};
    for (size_t i = 0; i < younger.size(); ++i) {
        const uint32_t worker = i / UrmaSlotsPerPe;
        Scenario small{addr(9, GM + i * 128), addr(7, GM + 8192 + i * 128), 1, 128, 0, 0};
        younger[i] = c->post(small, worker);
    }
    // Cross-peer grants can pass the blocked large request, but no more than
    // one transport depth of younger grants before the large head is reserved.
    until([&] {
        return c->maps >= UrmaTransport::Depth;
    });
    assert(c->maps == UrmaTransport::Depth && a->maps == 1);
    b->resume();
    a->complete(occupied);
    a->complete(waiting);
    for (size_t i = 0; i < younger.size(); ++i)
        c->complete(younger[i], i / UrmaSlotsPerPe);
    assert(!std::memcmp(a->gm.data() + 4096, b->gm.data() + 4096, Capacity));
    assert(!std::memcmp(c->gm.data(), b->gm.data() + 8192, younger.size() * 128));
    auto fa = std::async(std::launch::async, [&] {
        return a->engine->finish();
    });
    auto fb = std::async(std::launch::async, [&] {
        return b->engine->finish();
    });
    assert(c->engine->finish() && fa.get() && fb.get());
}

void persistent_service(const std::string &path) {
    Pair pair(path, 128);
    pair.start();
    auto stale = pair.a->post(strided());
    pair.a->complete(stale);
    pair.finish();
    const auto source_tid = pair.a->map_thread;
    const auto target_tid = pair.b->dma_thread;
    assert(source_tid != std::thread::id{} && target_tid != std::thread::id{} && source_tid != target_tid);

    const std::vector<int32_t> ids{3, 7};
    const std::map<uint32_t, Device *> peers{{3, pair.a.get()}, {7, pair.b.get()}};
    for (auto *d : {pair.a.get(), pair.b.get()})
        d->bind(path + "-next", ids, peers);
    pair.start();
    rejected([&] {
        pair.a->test(stale);
    });
    pair.a->complete(pair.a->post(strided(2)));
    pair.finish();
    assert(pair.a->map_thread == source_tid && pair.b->dma_thread == target_tid);

    // A cancelled context drains before a fresh context uses the same service.
    for (auto *d : {pair.a.get(), pair.b.get()})
        d->bind(path + "-cancel", ids, peers);
    pair.start();
    pair.a->engine->cancel();
    pair.finish(false);
    pair.b->set_epoch(0);
    for (auto *d : {pair.a.get(), pair.b.get()})
        d->bind(path + "-recover", ids, peers);
    pair.start();
    // The source is retired (no PE issues a request) yet the service responds
    // to Read using this run's context and protection.
    auto retired = std::async(std::launch::async, [&] {
        return pair.a->engine->finish();
    });
    auto t = strided();
    t.operation = UrmaOperation::Read;
    pair.b->complete(pair.b->post(t));
    assert(pair.b->engine->finish() && retired.get());
    assert(pair.a->map_thread == source_tid && pair.b->dma_thread == target_tid && pair.b->epoch() == 1);
}

void active_out_source(const std::string &path) {
    Pair pair(path, 512, true, 3, 7, 1, true);
    pair.start();
    auto t = strided();
    t.src_addr = addr(3, SRAM + 1024);
    for (size_t i = 0; i < 64; ++i)
        pair.a->sram[1024 + i] = uint8_t(i + 1);
    pair.a->complete(pair.a->post(t));
    assert(pair.b->sram[1032] == 1 && pair.b->epoch() == 1);
    t.operation = UrmaOperation::Read;
    t.notify_value = 2;
    const auto e = pair.b->post(t);
    rejected([&] {
        pair.b->wait(e);
    });
    pair.finish(false);
    assert(pair.b->epoch() == 1 && pair.b->dma_count == 1);
}

void read_fence(const std::string &path) {
    auto a = std::make_unique<Device>(3, 128), b = std::make_unique<Device>(7, 128),
         c = std::make_unique<Device>(9, 128);
    std::vector<int32_t> ids{3, 7, 9};
    std::map<uint32_t, Device *> peers{{3, a.get()}, {7, b.get()}, {9, c.get()}};
    for (auto *d : {a.get(), b.get(), c.get()})
        d->bind(path, ids, peers);
    for (auto *d : {a.get(), b.get(), c.get()})
        d->engine->start();
    b->gm[0] = 20;
    a->gm[1] = 42;
    a->gm[2] = 73;
    a->pause();
    b->pause();
    Scenario before{addr(3, GM + 2), addr(7, GM), 1, 1, 0, 0};
    auto prior_write = a->post(before);
    Scenario pull{addr(7, GM), addr(3, GM), 1, 1, 0, 0, addr(3, SRAM + NotifyOffset), 1, UrmaOperation::Read};
    auto read = a->post(pull);
    until([&] {
        return b->dma_entered.load() == 1;
    });
    assert(b->maps == 0 && b->gm[0] == 20);  // Read cannot pass prior Write.
    b->resume();
    a->complete(prior_write);
    until([&] {
        return a->dma_entered.load() == 1;
    });
    Scenario push{addr(3, GM + 1), addr(7, GM), 1, 1, 0, 0};
    auto write = a->post(push);
    push.dst_addr = addr(9, GM);
    a->complete(a->post(push, 1), 1);
    assert(c->gm[0] == 42 && b->gm[0] == 73 && a->epoch() == 0);
    assert(!a->test(read) && !a->test(write));
    a->resume();
    a->notice(1);
    a->complete(read);
    a->complete(write);
    assert(a->gm[0] == 73 && b->gm[0] == 42);
    auto fa = std::async(std::launch::async, [&] {
        return a->engine->finish();
    });
    auto fb = std::async(std::launch::async, [&] {
        return b->engine->finish();
    });
    assert(c->engine->finish() && fa.get() && fb.get());
}

void bidirectional(const std::string &path) {
    Pair pair(path, 128);
    auto &a = *pair.a;
    auto &b = *pair.b;
    a.gm[0] = 23;
    b.gm[0] = 57;
    pair.start();
    Scenario aw{addr(3, GM), addr(7, GM + 128), 1, 1, 0, 0};
    Scenario bw{addr(7, GM), addr(3, GM + 128), 1, 1, 0, 0};
    Scenario ar{addr(7, GM + 128), addr(3, GM + 512), 1, 1, 0, 0, 0, 0, UrmaOperation::Read};
    Scenario br{addr(3, GM + 128), addr(7, GM + 512), 1, 1, 0, 0, 0, 0, UrmaOperation::Read};
    auto ae = a.post(aw);
    auto be = b.post(bw);
    auto ap = a.post(ar);
    auto bp = b.post(br);
    a.complete(ae);
    b.complete(be);
    a.complete(ap);
    b.complete(bp);
    assert(a.gm[128] == 57 && b.gm[128] == 23 && a.gm[512] == 23 && b.gm[512] == 57);
    pair.finish();
}

void invalid(const std::string &path) {
    Pair pair(path, 512, true, 3, 7, 2);
    auto &a = *pair.a;
    auto &b = *pair.b;
    pair.start();
    auto t = strided();
    const auto valid = a.request(t);
    rejected([&] {
        a.post_public(valid, PE_PER_CORE);
    });  // SRAM belongs to another Core
    auto wrong = valid;
    wrong.peer_rank = 2;
    rejected([&] {
        a.post_public(wrong);
    });
    wrong = valid;
    wrong.peer_rank = 0;
    rejected([&] {
        a.post_public(wrong);
    });
    // Simulation host storage is separate from the low logical ranges.
    assert(a.native(SRAM + 4) > GM + MemoryBytes && b.native(SRAM + 1032) > GM + MemoryBytes);
    wrong = valid;
    wrong.src_addr = a.native(SRAM + 4);
    rejected([&] {
        a.post_public(wrong);
    });
    wrong = valid;
    wrong.src_addr = addr(3, SRAM + 4);
    rejected([&] {
        a.post_public(wrong);
    });
    wrong = valid;
    wrong.dst_addr = addr(7, SRAM + 1032);
    rejected([&] {
        a.post_public(wrong);
    });
    wrong = valid;
    wrong.notify_addr = addr(7, SRAM + NotifyOffset);
    rejected([&] {
        a.post_public(wrong);
    });
    t = strided();
    t.dst_addr = addr(3, SRAM + 1032);
    rejected([&] {
        a.post(t);
    });
    t = strided();
    t.src_addr = addr(3, SRAM + 1024);
    rejected([&] {
        a.post(t);
    });
    t = strided();
    t.src_addr = addr(3, L2AddressMask - 1);
    rejected([&] {
        a.post(t);
    });
    t = strided();
    t.dst_stride_bytes = 11;
    rejected([&] {
        a.post(t);
    });
    t = strided();
    t.rows = UINT64_MAX;
    rejected([&] {
        a.post(t);
    });
    t = strided();
    t.notify_addr = addr(7, SRAM + 1032);
    rejected([&] {
        a.post(t);
    });
    t = strided();
    t.notify_addr = addr(7, SRAM + NotifyOffset + 1);
    rejected([&] {
        a.post(t);
    });
    wrong = valid;
    wrong.operation = static_cast<UrmaOperation>(99);
    rejected([&] {
        a.post_public(wrong);
    });
    wrong = b.request(
        Scenario{
            addr(3, SRAM + 4), addr(7, SRAM + 1032), 3, 12, 20, 24, addr(7, SRAM + NotifyOffset), 1, UrmaOperation::Read
        }
    );
    rejected([&] {
        b.post_public(wrong, PE_PER_CORE);
    });
    const auto pull = wrong;
    wrong.src_addr = addr(3, SRAM + 4);
    rejected([&] {
        b.post_public(wrong);
    });
    wrong = pull;
    wrong.dst_addr = b.native(SRAM + 1032);
    rejected([&] {
        b.post_public(wrong);
    });
    wrong = pull;
    wrong.notify_addr = b.native(SRAM + NotifyOffset);
    rejected([&] {
        b.post_public(wrong);
    });
    rejected([&] {
        b.port.wait_notify(b.port.engine, 0, b.native(SRAM + NotifyOffset), 1, Timeout);
    });
    rejected([&] {
        b.port.wait_notify(b.port.engine, 0, addr(7, SRAM + NotifyOffset), 1, Timeout);
    });
    rejected([&] {
        b.notice(0);
    });
    pair.finish();
    // Owner-side protection/range rejection is asynchronous, with no DMA,
    // notification or application-memory mutation on any invalid request.
    for (int kind = 0; kind < 3; ++kind) {
        Pair bad(path + "-" + std::to_string(kind), 512, true);
        bad.b->sram.fill(0x5a);
        bad.b->set_epoch(0);
        bad.start();
        t = strided();
        if (kind == 0) t.dst_addr = addr(7, SRAM + 900);              // input-only destination
        if (kind == 1) t.dst_addr = addr(7, SRAM + MemoryBytes - 8);  // exceeds region
        if (kind == 2) t.notify_addr = addr(7, SRAM + 1920);          // ordinary output, no notify permission
        const auto event = bad.a->post(t);
        rejected([&] {
            bad.a->wait(event);
        });
        bad.finish(false);
        assert(bad.b->epoch() == 0 && bad.b->dma_count == 0 && bad.a->maps == 0);
        assert(
            bad.b->sram[900] == 0x5a && bad.b->sram[1032] == 0x5a && bad.b->sram[MemoryBytes - 8] == 0x5a &&
            bad.b->sram[1920] == 0x5a
        );
    }
}

void logical_endpoints(const std::string &path) {
    Pair pair(path, 128, false, 3, 7, 2);
    pair.start();
    auto &a = *pair.a;
    auto &b = *pair.b;
    a.sram[8] = 42;
    // Same owning-Device L2 representation at both ends. The remote SRAM
    // Core is inferred from its address; the local one is selected by the PE.
    const UrmaTransfer write{SRAM + 8, SRAM1 + 8, 1, 1, 1, 0, 0, SRAM1 + NotifyOffset, 1};
    auto wrong = write;
    wrong.src_addr = SRAM1 + 8;
    rejected([&] {
        a.post_public(wrong);
    });
    a.complete(a.post_public(write));
    rejected([&] {
        b.port.wait_notify(b.port.engine, 0, SRAM1 + NotifyOffset, 1, Timeout);
    });
    b.port.wait_notify(b.port.engine, PE_PER_CORE, SRAM1 + NotifyOffset, 1, Timeout);
    assert(b.sram1[8] == 42 && b.sram[8] == 0);
    const UrmaTransfer read{SRAM1 + 8, SRAM + 32, 1, 1, 1, 0, 0, SRAM + NotifyOffset, 1, UrmaOperation::Read};
    wrong = read;
    wrong.dst_addr = SRAM1 + 32;
    rejected([&] {
        a.post_public(wrong);
    });
    wrong = read;
    wrong.notify_addr = SRAM1 + NotifyOffset;
    rejected([&] {
        a.post_public(wrong);
    });
    a.complete(a.post_public(read));
    a.notice(1);
    assert(a.sram[32] == 42 && a.sram1[32] == 0);
    pair.finish();
}

void notify_conflict(const std::string &path) {
    auto a = std::make_unique<Device>(3, 128), b = std::make_unique<Device>(7, 128),
         c = std::make_unique<Device>(9, 128);
    const std::vector<int32_t> ids{3, 7, 9};
    const std::map<uint32_t, Device *> peers{{3, a.get()}, {7, b.get()}, {9, c.get()}};
    for (auto *d : {a.get(), b.get(), c.get()})
        d->bind(path, ids, peers);
    for (auto *d : {a.get(), b.get(), c.get()})
        d->engine->start();
    b->pause();
    auto accepted = a->post(strided());
    until([&] {
        return b->dma_entered == 1;
    });
    // A's notification remains reserved while its destination DMA is live.
    // B's local source and C's peer destination must not alias this word.
    UrmaTransfer local{SRAM + NotifyOffset, GM, 2, 1, 4, 0, 0};
    rejected([&] {
        b->post_public(local);
    });
    rejected([&] {
        b->notice(1, 1032);
    });                          // pending payload is not an atomic Notify word
    assert(!a->test(accepted));  // this was an admission rejection, not a timeout/cancel
    UrmaTransfer remote{GM, SRAM + NotifyOffset, 1, 1, 4, 0, 0};
    auto conflicting = c->post_public(remote);
    // Asynchronous owner-side rejection cancels before either publication.
    rejected([&] {
        c->wait(conflicting);
    });
    rejected([&] {
        a->wait(accepted);
    });
    b->resume();
    auto fa = std::async(std::launch::async, [&] {
        return a->engine->finish();
    });
    auto fb = std::async(std::launch::async, [&] {
        return b->engine->finish();
    });
    assert(!c->engine->finish() && !fa.get() && !fb.get());
    assert(!b->epoch() && b->dma_count == 1);
}

void notify_stride_holes(const std::string &path) {
    Pair pair(path, 128);
    pair.start();
    auto &a = *pair.a;
    auto &b = *pair.b;
    a.sram[0] = 33;
    a.sram[4] = 44;
    // The notification lies in the gap between rows: it does not alias a payload.
    UrmaTransfer t{SRAM, SRAM + 128, 1, 2, 4, 4, 8, SRAM + 132, 1};
    a.complete(a.post_public(t));
    b.notice(1, 132);
    assert(b.sram[128] == 33 && b.sram[136] == 44);
    pair.finish();
}

void cancel_drain(const std::string &path) {
    Pair pair(path, 128);
    auto &a = *pair.a;
    auto &b = *pair.b;
    pair.start();
    b.pause();
    auto t = strided();
    auto e = a.post(t);
    until([&] {
        return b.dma_entered.load() == 1;
    });
    rejected([&] {
        a.wait(e, 0, 5);
    });
    auto finish = std::async(std::launch::async, [&] {
        return a.engine->finish();
    });
    assert(finish.wait_for(10ms) == std::future_status::timeout);
    b.resume();
    assert(!b.engine->finish() && !finish.get());
    assert(b.epoch() == 0);  // accepted DMA drains, but no success publication
}

void timeout(const std::string &path) {
    for (auto op : {UrmaOperation::Read, UrmaOperation::Write}) {
        Pair pair(path + (op == UrmaOperation::Read ? "-read" : "-write"), 128);
        auto &a = *pair.a;
        auto &b = *pair.b;
        auto &issuer = op == UrmaOperation::Read ? b : a;
        issuer.engine->start();
        auto t = strided();
        t.operation = op;
        auto event = issuer.post(t);
        rejected([&] {
            issuer.wait(event, 0, 5);
        });
        pair.finish(false);
        assert(!b.epoch());
    }
    Pair pair(path + "-notify", 128);
    pair.start();
    pair.b->set_epoch(12);
    rejected([&] {
        pair.b->notice(13, NotifyOffset, 5);
    });
    pair.finish(false);
}

void subset(const std::string &path) {
    auto a = std::make_unique<Device>(3, 128), b = std::make_unique<Device>(7, 128);
    const std::vector<int32_t> topology{3, 7, 9}, participants{7, 3};
    const std::map<uint32_t, Device *> peers{{3, a.get()}, {7, b.get()}};
    a->bind(path, topology, peers);
    b->bind(path, topology, peers);
    a->engine->start([&] {
        a->select(participants);
    });
    b->engine->start([&] {
        b->select(participants);
    });
    a->sram[4] = 42;
    UrmaTransfer t{SRAM + 4, SRAM + 1032, 0, 1, 1, 0, 0};
    auto bad = t;
    bad.peer_rank = 2;
    rejected([&] {
        a->post_public(bad);
    });  // rank 2 absent from the actual group
    bad = t;
    bad.peer_rank = 1;
    rejected([&] {
        a->post_public(bad);
    });  // local rank, not physical Device
    a->complete(a->post_public(t));
    assert(b->sram[1032] == 42);
    UrmaTransfer read{SRAM + 1032, SRAM + 16, 0, 1, 1, 0, 0, SRAM + NotifyOffset, 1, UrmaOperation::Read};
    a->complete(a->post_public(read));
    assert(a->sram[16] == 42 && a->epoch() == 1);
    auto fa = std::async(std::launch::async, [&] {
        return a->engine->finish();
    });
    assert(b->engine->finish() && fa.get());
}

void unreleased(const std::string &path) {
    Pair pair(path, 128);
    pair.start();
    auto e = pair.a->post(strided());
    pair.a->wait(e);
    assert(!pair.a->engine->finish());  // completed but still owns its ticket
    assert(!pair.b->engine->finish());
}

void duplicate_epoch(const std::string &path) {
    Pair pair(path, 128);
    pair.start();
    auto t = strided();
    pair.a->sram[4] = 42;
    pair.a->complete(pair.a->post(t));
    pair.a->sram[4] = 17;
    auto e = pair.a->post(t);
    rejected([&] {
        pair.a->wait(e);
    });
    pair.finish(false);
    assert(pair.b->epoch() == 1 && pair.b->sram[1032] == 42 && pair.b->dma_count == 1);
}

void retirement(const std::string &path) {
    Pair pair(path, 128);
    pair.start();
    pair.b->gm[0] = 42;
    auto done = std::async(std::launch::async, [&] {
        return pair.b->engine->finish();
    });
    assert(done.wait_for(10ms) == std::future_status::timeout);
    pair.a->complete(pair.a->post(strided()));
    Scenario read{addr(7, GM), addr(3, GM), 1, 1, 0, 0, 0, 0, UrmaOperation::Read};
    pair.a->complete(pair.a->post(read));
    assert(pair.a->gm[0] == 42 && pair.a->engine->finish() && done.get());
}

void peer_exit(const std::string &path, bool retired) {
    pid_t pid = fork();
    assert(pid >= 0);
    if (!pid) {
        UrmaTransport transport(path, {3, 7}, 7, PE_PER_CORE * UrmaSlotsPerPe);
        transport.activate();
        if (retired) transport.retire();
        _exit(0);
    }
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && !WEXITSTATUS(status));
    auto a = std::make_unique<Device>(3, 128);
    a->bind(path, {3, 7}, {});
    a->engine->start();
    rejected([&] {
        const auto event = a->post(strided());
        a->wait(event);
    });
    assert(!a->engine->finish());
}

void retired_idle_peer_exit(const std::string &path) {
    // No outstanding request can keep the service busy. A retired endpoint
    // that died without publishing quiescence is not a successful drain.
    pid_t pid = fork();
    assert(pid >= 0);
    if (!pid) {
        UrmaTransport transport(path, {3, 7}, 7, PE_PER_CORE * UrmaSlotsPerPe);
        transport.activate();
        transport.retire();
        _exit(0);
    }
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && !WEXITSTATUS(status));
    auto a = std::make_unique<Device>(3, 128);
    a->bind(path, {3, 7}, {});
    a->engine->start();
    assert(!a->engine->finish());
}

void unresponsive_peer(const std::string &path) {
    // A live but permanently nonresponsive active endpoint provides no proof
    // that Batcher is safe to reuse. Only the Device owner child may fail-stop.
    UrmaTransport remote(path, {3, 7}, 7, PE_PER_CORE * UrmaSlotsPerPe);
    remote.activate();
    pid_t pid = fork();
    assert(pid >= 0);
    if (!pid) {
        const rlimit no_core{0, 0};
        assert(setrlimit(RLIMIT_CORE, &no_core) == 0);
        auto a = std::make_unique<Device>(3, 128);
        a->bind(path, {3, 7}, {});
        a->engine->start();
        a->engine->cancel();
        // Cancellation must not return as a reusable context.
        a->engine->finish();
        _exit(1);
    }
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid && WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT);
}

void retired_read_peer_exit(const std::string &path) {
    // Both endpoints retire, but the requester dies before sending Read Done.
    // The source has no local ticket and must detect the unquiesced peer.
    int ready[2];
    assert(pipe(ready) == 0);
    pid_t pid = fork();
    assert(pid >= 0);
    if (!pid) {
        close(ready[0]);
        UrmaTransport transport(path, {3, 7}, 7, PE_PER_CORE * UrmaSlotsPerPe);
        transport.activate();
        assert(write(ready[1], "R", 1) == 1);
        close(ready[1]);
        UrmaWireTransfer t{addr(3, SRAM),      addr(7, SRAM), 0, 0, 0, 0, 0, 0, addr(7, SRAM + NotifyOffset), 1,
                           UrmaOperation::Read};
        assert(transport.send(0, {UrmaTransport::Kind::ReadRequest, 1, 1, t, {}}));
        const auto deadline = UrmaTransport::Clock::now() + 4s;
        for (;;) {
            const auto stamp = transport.snapshot();
            if (auto response = transport.receive(0, false)) {
                assert(response->kind == UrmaTransport::Kind::StageReady);
                break;
            }
            assert(UrmaTransport::Clock::now() < deadline);
            transport.wait(stamp, deadline);
        }
        transport.retire();
        while (!transport.drained()) {
            const auto stamp = transport.snapshot();
            assert(UrmaTransport::Clock::now() < deadline);
            if (!transport.drained()) transport.wait(stamp, deadline);
        }
        _exit(0);
    }
    close(ready[1]);
    char message = 0;
    assert(read(ready[0], &message, 1) == 1 && message == 'R');
    close(ready[0]);
    auto a = std::make_unique<Device>(3, 128);
    a->bind(path, {3, 7}, {});
    a->engine->start();
    assert(!a->engine->finish());
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && !WEXITSTATUS(status));
}

void commit_cancel_order(const std::string &path) {
    UrmaTransport a(path, {3, 7}, 3, 2), b(path, {3, 7}, 7, 2);
    assert(a.try_commit());  // Commit wins before cancellation.
    assert(b.cancel());
    assert(!a.try_commit() && !a.cancel());  // Cancellation wins before subsequent commit.
}

#ifdef __linux__
void cancel_at_commit(const std::string &path) {
    const auto *trace = std::getenv("SIMPLER_WSE_URMA_TRACE");
    if (!trace || !*trace) return;
    Pair pair(path, 128);
    pair.start();
    cancel_on_rx_write.store(pair.a->engine.get());
    const auto e = pair.a->post(strided());
    rejected([&] {
        pair.a->wait(e);
    });
    pair.finish(false);
    assert(!cancel_on_rx_write.load() && pair.b->dma_count == 1 && pair.b->epoch() == 0);
}

void mapping_failure(const std::string &path) {
    auto a = std::make_unique<Device>(3, 128), b = std::make_unique<Device>(7, 128);
    const std::map<uint32_t, Device *> peers{{3, a.get()}, {7, b.get()}};
    auto fail_open = [&] {
        fail_mapping = true;
        try {
            b->bind(path, {3, 7}, peers);
            assert(false);
        } catch (const std::system_error &error) {
            assert(!fail_mapping && error.code().value() == ENOMEM);
        }
    };
    fail_open();
    assert(access(path.c_str(), F_OK) == -1 && errno == ENOENT);
    a->bind(path, {3, 7}, peers);
    fail_open();  // A failed join must not unlink the first endpoint.
    b->bind(path, {3, 7}, peers);
    a->engine->start();
    b->engine->start();
    a->complete(a->post(strided()));
    auto fa = std::async(std::launch::async, [&] {
        return a->engine->finish();
    });
    assert(b->engine->finish() && fa.get());
}
#endif

int main(int argc, char **argv) {
    assert(argc == 2 || argc == 3);
    const std::string base(argv[1]);
    if (argc == 3) {
        assert(std::string_view(argv[2]) == "unresponsive");
        unresponsive_peer(base);
        return 0;
    }
    exchange(base);
    mixtures(base + "-mix");
    backpressure(base + "-queue");
    variable_grants(base + "-variable");
    allocation_fairness(base + "-fair");
    persistent_service(base + "-persistent");
    active_out_source(base + "-out-source");
    read_fence(base + "-fence");
    bidirectional(base + "-bidirectional");
    invalid(base + "-invalid");
    logical_endpoints(base + "-logical-endpoints");
    notify_conflict(base + "-notify-conflict");
    notify_stride_holes(base + "-notify-holes");
    cancel_drain(base + "-drain");
    timeout(base + "-timeout");
    subset(base + "-subset");
    retirement(base + "-retirement");
    unreleased(base + "-unreleased");
    duplicate_epoch(base + "-duplicate-epoch");
    peer_exit(base + "-peer-exit", false);
    peer_exit(base + "-retired-exit", true);
    retired_idle_peer_exit(base + "-retired-idle-exit");
    retired_read_peer_exit(base + "-retired-read-exit");
    commit_cancel_order(base + "-commit-order");
#ifdef __linux__
    cancel_at_commit(base + "-commit-cancel");
    mapping_failure(base + "-mapping");
#endif
}
