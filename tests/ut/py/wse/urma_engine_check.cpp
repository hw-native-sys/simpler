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
#include <array>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <future>
#include <memory>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/wait.h>
#include <system_error>
#include <unistd.h>
#include <utility>

#ifdef __linux__
static thread_local bool fail_mapping = false;
extern "C" void *__real_mmap(void *, size_t, int, int, int, off_t);
extern "C" void *__wrap_mmap(void *address, size_t length, int protection, int flags, int fd, off_t offset) {
    if (fail_mapping && (flags & MAP_SHARED) && fd >= 0) {
        fail_mapping = false;
        errno = ENOMEM;
        return MAP_FAILED;
    }
    return __real_mmap(address, length, protection, flags, fd, offset);
}

static std::atomic<void *> pause_at{nullptr};
static std::atomic<const void *> paused_source{nullptr};
static void pause_copy(void *dst) {
    paused_source.store(nullptr);
    pause_at.store(dst);
}
static void wait_for_copy(const void *expected_source) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!paused_source.load())
        assert(std::chrono::steady_clock::now() < deadline);
    assert(paused_source.load() == expected_source);
}
extern "C" void *__real_memcpy(void *, const void *, size_t);
extern "C" void *__wrap_memcpy(void *dst, const void *src, size_t bytes) {
    if (pause_at.load() == dst && dst) {
        paused_source.store(src);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (pause_at.load())
            assert(std::chrono::steady_clock::now() < deadline);
    }
    return __real_memcpy(dst, src, bytes);
}
#endif

using namespace wse;
namespace {
template <class F>
void rejected(F check) {
    try {
        check();
    } catch (const std::exception &) {
        return;
    }
    assert(false);
}

// Fixture buffers outlive their engines. Each mapping names one Core's SRAM or one Device's GM.
struct Source {
    uint32_t device;
    int32_t core;
    const std::byte *base;
    size_t size;

    template <class Buffer>
    Source(uint32_t device, int32_t core, const Buffer &bytes) :
        device(device),
        core(core),
        base(reinterpret_cast<const std::byte *>(bytes.data())),
        size(bytes.size()) {}
};

UrmaSourceMapper sources(std::vector<Source> ranges = {}) {
    return [ranges = std::move(ranges)](uint32_t device, int32_t core, uint64_t offset, uint64_t bytes) {
        for (const auto &r : ranges) {
            if (r.device != device || r.core != core) continue;
            assert(offset <= r.size && bytes <= r.size - offset);
            return std::shared_ptr<const std::byte>(r.base + offset, [](const std::byte *) {});
        }
        throw std::invalid_argument("unexpected URMA source");
    };
}

struct Device {
    alignas(64) std::array<unsigned char, 2048> memory{};
    uint64_t base = reinterpret_cast<uintptr_t>(memory.data());
    std::array<UrmaRegistration, 3> windows{
        {{0, 1, 7, UrmaAccess::Read, base, 1024},
         {0, 2, 7, UrmaAccess::Write, base + 1024, 960},
         {0, 3, 7, UrmaAccess::Notify, base + 1984, 64}}
    };
    std::vector<SramAllocation> allocations(uint32_t id) const { return {{base, memory.size(), 0, id}}; }
    UrmaEngine open(
        const std::string &path, uint32_t id, UrmaSourceMapper map = sources(),
        const std::vector<int32_t> &devices = {3, 7}
    ) {
        return UrmaEngine(path, devices, id, 4, allocations(id), windows.data(), windows.size(), std::move(map));
    }
};
constexpr UrmaTransfer packet{{3, 0, 1, 7}, {7, 0, 2, 7}, 4, 8, 3, 12, 20, 24, {7, 0, 3, 7}, 0, 1};

void exchange(const std::string &path) {
    Device a, b;
    a.memory.fill(42);
    b.memory.fill(123);
    auto sender = a.open(path, 3);
    auto receiver = b.open(path, 7, sources({{3, 0, a.memory}}));
    const auto tx = sender.port(), rx = receiver.port();
    sender.start();
    auto submit = [&](UrmaTransfer t) {
        return tx.submit(tx.engine, 0, t);
    };
    for (auto field :
         {&UrmaTransfer::src_offset, &UrmaTransfer::dst_offset, &UrmaTransfer::rows, &UrmaTransfer::row_bytes,
          &UrmaTransfer::src_stride_bytes, &UrmaTransfer::dst_stride_bytes, &UrmaTransfer::notify_offset}) {
        auto t = packet;
        t.*field = UINT64_MAX;
        rejected([&] {
            submit(t);
        });
    }
    auto bad = packet;
    bad.dst.id = 1;
    rejected([&] {
        submit(bad);
    });
    bad = packet;
    bad.src.generation++;
    rejected([&] {
        submit(bad);
    });
    bad = packet;
    bad.dst.device = 3;
    rejected([&] {
        submit(bad);
    });
    bad = packet;
    bad.notify_offset = 1;
    rejected([&] {
        submit(bad);
    });
    bad = packet;
    bad.dst_stride_bytes = 4;
    rejected([&] {
        submit(bad);
    });
    rejected([&] {
        tx.submit(tx.engine, 4, packet);
    });

    auto event = submit(packet);
    auto next = packet;
    next.notify_value = 2;
    next.dst_offset = 128;
    next.notify_offset = 4;
    auto second = submit(next);
    rejected([&] {
        submit(packet);
    });
    // The sender cannot complete a ticket before the receiver starts.
    assert(!tx.test(tx.engine, 0, event));
    assert(tx.has_tickets(tx.engine, 0));
    assert(b.memory[1032] == 123);
    rejected([&] {
        tx.release(tx.engine, 0, event);
    });
    rejected([&] {
        tx.test(tx.engine, 1, event);
    });
#ifdef __linux__
    // Hold the target between the first and second row.
    pause_copy(b.memory.data() + 1056);
#endif
    receiver.start();
#ifdef __linux__
    wait_for_copy(a.memory.data() + 24);
    assert(b.memory[1032] == 42 && b.memory[1056] == 123);
    assert(__atomic_load_n(reinterpret_cast<uint32_t *>(b.memory.data() + 1984), __ATOMIC_ACQUIRE) == 0);
    assert(!tx.test(tx.engine, 0, event));
    pause_at.store(nullptr);
#endif
    rx.wait_notify(rx.engine, 0, packet.notify, 0, 1, 2000);
    for (unsigned row = 0; row < 3; ++row) {
        const auto *start = b.memory.data() + 1032 + row * 24;
        assert(start[-1] == 123 && start[12] == 123);
        assert(std::memcmp(start, a.memory.data() + 4 + row * 20, 12) == 0);
    }
    tx.wait(tx.engine, 0, second, 2000);
    tx.wait(tx.engine, 0, event, 2000);
    assert(tx.test(tx.engine, 0, event));
    rejected([&] {
        submit(packet);
    });
    tx.release(tx.engine, 0, event);
    rejected([&] {
        tx.release(tx.engine, 0, event);
    });
    tx.release(tx.engine, 0, second);
    for (uint32_t epoch = 2; epoch <= 50; ++epoch) {
        auto t = packet;
        t.rows = t.row_bytes = 0;
        t.notify_value = epoch;
        auto e = submit(t);
        rejected([&] {
            tx.test(tx.engine, 0, event);
        });
        rx.wait_notify(rx.engine, 0, packet.notify, 0, epoch, 2000);
        tx.wait(tx.engine, 0, e, 2000);
        tx.release(tx.engine, 0, e);
    }
    auto plain = packet;
    plain.notify = {};
    plain.notify_value = 0;
    plain.dst_offset = 256;
    auto write = submit(plain);
    tx.wait(tx.engine, 0, write, 2000);
    tx.release(tx.engine, 0, write);
    assert(b.memory[1280] == 42);
    rejected([&] {
        rx.wait_notify(rx.engine, 0, packet.notify, 0, 49, 100);
    });
    assert(!tx.has_tickets(tx.engine, 0));
    auto done = std::async(std::launch::async, [&] {
        return receiver.finish();
    });
    assert(sender.finish() && done.get());
}

void queued_writes(const std::string &path) {
    // Two Cores submit twice the transport depth before the receiver starts.
    Device first, second, target;
    const UrmaRegistration windows[] = {first.windows[0], {1, 1, 7, UrmaAccess::Read, second.base, 1024}};
    UrmaEngine sender(
        path, {3, 7}, 3, 4, {{first.base, first.memory.size(), 0, 3}, {second.base, second.memory.size(), 1, 3}},
        windows, 2, sources()
    );
    auto receiver = target.open(path, 7, sources({{3, 0, first.memory}, {3, 1, second.memory}}));
    const auto tx = sender.port(), rx = receiver.port();
    sender.start();
    std::array<UrmaEvent, 16> events{};
    std::array<std::future<void>, 8> workers;
    for (uint32_t worker = 0; worker < workers.size(); ++worker) {
        workers[worker] = std::async(std::launch::async, [&, worker] {
            const auto core = worker / PE_PER_CORE;
            auto &data = core ? second.memory : first.memory;
            for (uint32_t i = worker * 2; i < worker * 2 + 2; ++i) {
                const auto offset = i * 32;
                std::memset(data.data() + offset, i + 1, 32);
                events[i] = tx.submit(
                    tx.engine, worker,
                    {{3, core, 1, 7}, packet.dst, offset, offset, 1, 32, 0, 0, packet.notify, i * 4, 1}
                );
            }
        });
    }
    for (auto &worker : workers)
        worker.get();
    for (uint32_t i = 0; i < events.size(); ++i)
        assert(!tx.test(tx.engine, i / 2, events[i]));
    receiver.start();
    for (uint32_t i = 0; i < events.size(); ++i) {
        rx.wait_notify(rx.engine, 0, packet.notify, i * 4, 1, 2000);
        for (uint32_t j = 0; j < 32; ++j)
            assert(target.memory[1024 + i * 32 + j] == i + 1);
        tx.wait(tx.engine, i / 2, events[i], 2000);
        tx.release(tx.engine, i / 2, events[i]);
    }
    auto done = std::async(std::launch::async, [&] {
        return receiver.finish();
    });
    assert(sender.finish() && done.get());
}

struct GmDevice : Device {
    alignas(64) std::array<unsigned char, 2048> gm{};
    uint64_t gm_base = reinterpret_cast<uintptr_t>(gm.data());

    UrmaEngine
    open_gm(const std::string &path, uint32_t id, UrmaSourceMapper map, UrmaAccess access = UrmaAccess::Write) {
        const UrmaRegistration regions[] = {
            windows[0],
            windows[1],
            windows[2],
            {0, 4, 7, UrmaAccess::Read, gm_base, 1024, UrmaMemory::Global},
            {0, 5, 7, access, gm_base + 1024, 1024, UrmaMemory::Global}
        };
        return UrmaEngine(
            path, {3, 7}, id, 4, allocations(id), regions, std::size(regions), std::move(map), {gm_base, gm.size()}
        );
    }
};

void gm_and_pull(const std::string &path) {
    GmDevice a, b;
    a.memory.fill(17);
    a.gm.fill(29);
    b.memory.fill(71);
    b.gm.fill(91);
    auto left = a.open_gm(path, 3, sources({{7, GLOBAL_MEMORY, b.gm}}));
    auto right = b.open_gm(path, 7, sources({{3, 0, a.memory}, {3, GLOBAL_MEMORY, a.gm}}));
    const auto tx = left.port(), rx = right.port();
    left.start();
    // A Read completes after provider authorization and the final local copy.
    UrmaTransfer read{
        {7, 0, 4, 7, UrmaMemory::Global},
        {3, 0, 5, 7, UrmaMemory::Global},
        0,
        8,
        3,
        12,
        20,
        24,
        {3, 0, 3, 7},
        0,
        1,
        UrmaOperation::Read
    };
    auto invalid = read;
    invalid.src.memory = UrmaMemory::Sram;
    rejected([&] {
        tx.submit(tx.engine, 0, invalid);
    });
    invalid = read;
    invalid.dst_offset = 1024;
    rejected([&] {
        tx.submit(tx.engine, 0, invalid);
    });
    rejected([&] {
        tx.submit(tx.engine, 1 + PE_PER_CORE, read);
    });
    rejected([&] {
        rx.submit(rx.engine, 0, read);
    });
    auto event = tx.submit(tx.engine, 0, read);
    assert(!tx.test(tx.engine, 0, event));
#ifdef __linux__
    pause_copy(a.gm.data() + 1056);
#endif
    right.start();
#ifdef __linux__
    wait_for_copy(b.gm.data() + 20);
    assert(a.gm[1032] == 91 && a.gm[1056] == 29);
    assert(__atomic_load_n(reinterpret_cast<uint32_t *>(a.memory.data() + 1984), __ATOMIC_ACQUIRE) == 0);
    assert(!tx.test(tx.engine, 0, event));
    pause_at.store(nullptr);
#endif
    tx.wait_notify(tx.engine, 0, read.notify, 0, 1, 2000);
    tx.wait(tx.engine, 0, event, 2000);
    tx.release(tx.engine, 0, event);
    for (unsigned row = 0; row < 3; ++row)
        for (unsigned j = 0; j < 12; ++j)
            assert(a.gm[1032 + row * 24 + j] == 91);

    // Every combination of the two address spaces, in both submission directions.
    for (auto operation : {UrmaOperation::Write, UrmaOperation::Read}) {
        for (unsigned from = 0; from < 2; ++from) {
            for (unsigned to = 0; to < 2; ++to) {
                const auto sm = from ? UrmaMemory::Global : UrmaMemory::Sram;
                const auto dm = to ? UrmaMemory::Global : UrmaMemory::Sram;
                const unsigned offset = 256 + (4 * unsigned(operation) + 2 * from + to) * 64;
                UrmaTransfer t{{3, 0, from ? 4u : 1u, 7, sm},
                               {7, 0, to ? 5u : 2u, 7, dm},
                               0,
                               offset,
                               1,
                               32,
                               0,
                               0,
                               {},
                               0,
                               0,
                               operation};
                const auto &port = operation == UrmaOperation::Read ? rx : tx;
                const auto e = port.submit(port.engine, 0, t);
                port.wait(port.engine, 0, e, 2000);
                port.release(port.engine, 0, e);
                const auto &dest = to ? b.gm : b.memory;
                for (unsigned j = 0; j < 32; ++j)
                    assert(dest[1024 + offset + j] == (from ? 29 : 17));
                assert(dest[1024 + offset - 1] == (to ? 91 : 71));
                assert(dest[1024 + offset + 32] == (to ? 91 : 71));
            }
        }
    }
    auto done = std::async(std::launch::async, [&] {
        return right.finish();
    });
    assert(left.finish() && done.get());
}

void read_write_window(const std::string &path) {
    GmDevice a, b;
    a.windows[1].access = UrmaAccess::ReadWrite;
    std::memcpy(a.gm.data(), "abcdefghijkl", 12);
    auto left = a.open_gm(path, 3, sources({{7, GLOBAL_MEMORY, b.gm}}));
    auto right = b.open_gm(path, 7, sources({{3, GLOBAL_MEMORY, a.gm}}), UrmaAccess::ReadWrite);
    left.start();
    right.start();
    const auto port = left.port();
    const UrmaWindow pool{7, 0, 5, 7, UrmaMemory::Global};
    // Overlapping source rows produce two distinct destination rows.
    const UrmaTransfer write{{3, 0, 4, 7, UrmaMemory::Global}, pool, 0, 0, 2, 8, 4, 8};
    const auto sent = port.submit(port.engine, 0, write);
    port.wait(port.engine, 0, sent, 2000);
    port.release(port.engine, 0, sent);
    assert(std::memcmp(b.gm.data() + 1024, "abcdefghefghijkl", 16) == 0);

    // The same GM window serves both reads. A zero source stride repeats one row.
    const UrmaWindow local{3, 0, 2, 7};
    UrmaTransfer read{pool, local, 8, 0, 2, 8, 0, 8, {}, 0, 0, UrmaOperation::Read};
    auto bad = read;
    bad.notify = local;
    bad.notify_offset = 128;
    bad.notify_value = 1;
    rejected([&] {
        port.submit(port.engine, 0, bad);
    });
    const auto first = port.submit(port.engine, 0, read);
    read.src_offset = 0;
    read.dst_offset = 16;
    const auto second = port.submit(port.engine, 0, read);
    for (auto event : {second, first}) {
        port.wait(port.engine, 0, event, 2000);
        port.release(port.engine, 0, event);
    }
    assert(std::memcmp(a.memory.data() + 1024, "efghijklefghijklabcdefghabcdefgh", 32) == 0);
    auto done = std::async(std::launch::async, [&] {
        return right.finish();
    });
    assert(left.finish() && done.get());
}

void independent_pulls(const std::string &path) {
    Device a, b, c;
    const std::vector<int32_t> devices{3, 7, 11};
    std::memset(a.memory.data(), 42, 8);
    b.memory.fill(17);
    b.windows[0].access = UrmaAccess::ReadWrite;
    c.memory.fill(29);
    auto requester = a.open(path, 3, sources({{7, 0, b.memory}, {11, 0, c.memory}}), devices);
    auto slow = b.open(path, 7, sources({{3, 0, a.memory}}), devices);
    auto fast = c.open(path, 11, sources(), devices);
    const auto port = requester.port();
    requester.start();
    fast.start();
    const UrmaWindow ready{3, 0, 3, 7};
    UrmaTransfer read{{7, 0, 1, 7}, {3, 0, 2, 7}, 0, 0, 1, 8, 0, 0, ready, 0, 1, UrmaOperation::Read};
    const auto first = port.submit(port.engine, 0, read);
    // The next Write to Device 7 replaces the pending Read's source. Device 11 can progress independently.
    const auto overwrite = port.submit(port.engine, 1, {packet.src, read.src, 0, 0, 1, 8, 0, 0, packet.notify, 0, 1});
    read.src.device = 11;
    read.dst_offset = 8;
    read.notify_offset = 4;
    const auto last = port.submit(port.engine, 0, read);
    // Only the second provider is serving. Its event cannot stand for the whole batch.
    port.wait(port.engine, 0, last, 2000);
    port.wait_notify(port.engine, 0, ready, 4, 1, 2000);
    port.release(port.engine, 0, last);
    assert(!port.test(port.engine, 0, first));
    assert(a.memory[1024] == 0 && a.memory[1032] == 29);
    assert(__atomic_load_n(reinterpret_cast<uint32_t *>(a.memory.data() + 1984), __ATOMIC_ACQUIRE) == 0);
#ifdef __linux__
    pause_copy(a.memory.data() + 1024);
#endif
    slow.start();
#ifdef __linux__
    wait_for_copy(b.memory.data());
    // A round trip to Device 11 lets Device 7 process incoming work while the requester is paused.
    const auto peer = slow.port();
    const auto probe =
        peer.submit(peer.engine, 0, {{7, 0, 1, 7}, {11, 0, 2, 7}, 0, 0, 0, 0, 0, 0, {11, 0, 3, 7}, 0, 1});
    peer.wait(peer.engine, 0, probe, 2000);
    peer.release(peer.engine, 0, probe);
    assert(__atomic_load_n(reinterpret_cast<uint32_t *>(b.memory.data() + 1984), __ATOMIC_ACQUIRE) == 0);
    pause_at.store(nullptr);
#endif
    port.wait(port.engine, 0, first, 2000);
    port.wait_notify(port.engine, 0, ready, 0, 1, 2000);
    port.release(port.engine, 0, first);
    port.wait(port.engine, 1, overwrite, 2000);
    port.release(port.engine, 1, overwrite);
    assert(a.memory[1024] == 17 && a.memory[1032] == 29 && b.memory[0] == 42);
    auto one = std::async(std::launch::async, [&] {
        return slow.finish();
    });
    auto two = std::async(std::launch::async, [&] {
        return fast.finish();
    });
    assert(requester.finish() && one.get() && two.get());
}

void max_gm_page_batch(const std::string &path) {
    Device a, b;
    constexpr auto bytes = UrmaTransport::PayloadBytes;
    std::vector<unsigned char> source(bytes + 1), target(bytes + 1, 0xff);
    for (uint64_t i = 0; i < bytes; ++i)
        source[i] = i % 251;
    const uint64_t from = reinterpret_cast<uintptr_t>(source.data());
    const uint64_t to = reinterpret_cast<uintptr_t>(target.data());
    const UrmaRegistration input{0, 1, 7, UrmaAccess::Read, from, source.size(), UrmaMemory::Global};
    const UrmaRegistration output{0, 2, 7, UrmaAccess::Write, to, target.size(), UrmaMemory::Global};
    UrmaEngine sender(path, {3, 7}, 3, 4, a.allocations(3), &input, 1, sources(), {from, source.size()});
    UrmaEngine receiver(
        path, {3, 7}, 7, 4, b.allocations(7), &output, 1, sources({{3, GLOBAL_MEMORY, source}}), {to, target.size()}
    );
    sender.start();
    receiver.start();
    const auto port = receiver.port();
    UrmaTransfer t{
        {3, 0, 1, 7, UrmaMemory::Global},
        {7, 0, 2, 7, UrmaMemory::Global},
        0,
        0,
        1,
        bytes,
        0,
        0,
        {},
        0,
        0,
        UrmaOperation::Read
    };
    auto bad = t;
    bad.row_bytes++;
    rejected([&] {
        port.submit(port.engine, 0, bad);
    });
    auto event = port.submit(port.engine, 0, t);
    port.wait(port.engine, 0, event, 2000);
    port.release(port.engine, 0, event);
    assert(std::memcmp(target.data(), source.data(), bytes) == 0);
    assert(target.back() == 0xff);
    auto done = std::async(std::launch::async, [&] {
        return sender.finish();
    });
    assert(receiver.finish() && done.get());
}

void invalid_gm(const std::string &path) {
    GmDevice a;
    for (auto bad :
         {UrmaRegistration{0, 4, 7, UrmaAccess::Read, a.gm_base + a.gm.size(), 1, UrmaMemory::Global},
          UrmaRegistration{0, 4, 7, UrmaAccess::Read, a.base, 1, UrmaMemory::Global},
          UrmaRegistration{0, 4, 7, UrmaAccess::Notify, a.gm_base, 4, UrmaMemory::Global},
          UrmaRegistration{0, 4, 7, UrmaAccess::Read, a.gm_base, 1, UrmaMemory::Sram}}) {
        rejected([&] {
            UrmaEngine engine(path, {3, 7}, 3, 4, a.allocations(3), &bad, 1, sources(), {a.gm_base, a.gm.size()});
        });
    }
}

void unavailable_source(const std::string &path) {
    Device a, b;
    b.memory.fill(23);
    bool requested = false;
    auto sender = a.open(path, 3);
    auto receiver = b.open(path, 7, [&](uint32_t device, int32_t core, uint64_t offset, uint64_t bytes) {
        assert(device == 3 && core == 0 && offset == 0 && bytes == a.windows[0].bytes);
        requested = true;
        return std::shared_ptr<const std::byte>{};
    });
    sender.start();
    receiver.start();
    const auto tx = sender.port();
    const auto event = tx.submit(tx.engine, 0, packet);
    try {
        tx.wait(tx.engine, 0, event, 2000);
        assert(false);
    } catch (const std::runtime_error &error) {
        assert(std::string(error.what()).find("cancelled") != std::string::npos);
    }
    assert(!sender.finish() && !receiver.finish());
    assert(requested && b.memory[1032] == 23);
    assert(__atomic_load_n(reinterpret_cast<uint32_t *>(b.memory.data() + 1984), __ATOMIC_ACQUIRE) == 0);
}

void timeout_cancels(const std::string &path, bool notify, UrmaOperation operation = UrmaOperation::Write) {
    Device a, b;
    auto sender = a.open(path, 3);
    auto receiver = b.open(path, 7, sources({{3, 0, a.memory}}));
    auto tx = sender.port(), rx = receiver.port();
    sender.start();
    try {
        if (notify) {
            receiver.start();
            auto request = packet;
            request.notify_offset = 4;
            request.notify_value = 12;
            auto event = tx.submit(tx.engine, 0, request);
            tx.wait(tx.engine, 0, event, 2000);
            tx.release(tx.engine, 0, event);
            rx.wait_notify(rx.engine, 0, packet.notify, 4, 13, 10);
        } else {
            // No receiver service can acknowledge the ticket.
            auto request = packet;
            if (operation == UrmaOperation::Read) {
                request.src.device = 7;
                request.dst.device = request.notify.device = 3;
                request.operation = operation;
            }
            auto event = tx.submit(tx.engine, 0, request);
            assert(!tx.test(tx.engine, 0, event));
            tx.wait(tx.engine, 0, event, 10);
        }
        assert(false);
    } catch (const std::runtime_error &error) {
        assert(std::string(error.what()).find("timed out") != std::string::npos);
    }
    // The timeout is terminal even when the caller catches the exception.
    const auto &peer = notify ? tx : rx;
    try {
        peer.has_tickets(peer.engine, 0);
        assert(false);
    } catch (const std::runtime_error &error) {
        assert(std::string(error.what()).find("cancelled") != std::string::npos);
    }
    assert(!sender.finish() && !receiver.finish());
}

void drain(const std::string &path, bool cancel) {
    Device a, b, c;
    const std::vector<int32_t> devices{3, 7, 11};
    a.memory.fill(42);
    std::memcpy(b.memory.data(), "retiring", 8);
    auto sender = a.open(path, 3, sources({{7, 0, b.memory}}), devices);
    auto receiver = b.open(path, 7, sources({{3, 0, a.memory}}), devices);
    UrmaTransport observer(path, devices, 11, c.windows.data(), c.windows.size(), c.allocations(11));
    observer.retire();
    sender.start();
    receiver.start();

    // Only the receiver's retirement can ring the bell before the first post.
    const auto before = observer.snapshot();
    auto done = std::async(std::launch::async, [&] {
        return receiver.finish();
    });
    const auto deadline = UrmaTransport::Clock::now() + std::chrono::seconds(5);
    while (observer.snapshot() == before) {
        assert(UrmaTransport::Clock::now() < deadline);
        observer.wait(before, deadline);
    }
    assert(!observer.drained());
    if (cancel) {
        sender.cancel();
        assert(!sender.finish() && !done.get());
        return;
    }
    // A retired endpoint still accepts Writes and grants Reads until collective retirement.
    const auto port = sender.port();
    const UrmaTransfer read{{7, 0, 1, 7}, {3, 0, 2, 7}, 0, 0, 1, 8, 0, 0, {}, 0, 0, UrmaOperation::Read};
    for (const auto &request : {packet, read}) {
        auto event = port.submit(port.engine, 0, request);
        port.wait(port.engine, 0, event, 2000);
        port.release(port.engine, 0, event);
    }
    assert(b.memory[1032] == 42 && b.memory[1080] == 42);
    assert(std::memcmp(a.memory.data() + 1024, "retiring", 8) == 0);
    assert(sender.finish() && done.get() && observer.drained());
}

void exit_peer(const std::string &path, bool retired) {
    Device b;
    const pid_t pid = fork();
    assert(pid >= 0);
    if (!pid) {
        UrmaTransport receiver(path, {3, 7}, 7, b.windows.data(), b.windows.size(), b.allocations(7));
        if (retired) receiver.retire();
        _exit(0);
    }
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && !WEXITSTATUS(status));
}

#ifdef __linux__
void mapping_failure(const std::string &path) {
    Device a, b;
    const auto fail_open = [&] {
        fail_mapping = true;
        try {
            b.open(path, 7);
            assert(false);
        } catch (const std::system_error &e) {
            assert(!fail_mapping && e.code().value() == ENOMEM);
        }
    };
    fail_open();
    assert(access(path.c_str(), F_OK) == -1 && errno == ENOENT);

    // A failed join must preserve the first endpoint and its published registrations.
    auto sender = a.open(path, 3);
    fail_open();
    UrmaTransport receiver(path, {3, 7}, 7, b.windows.data(), b.windows.size(), b.allocations(7));
    assert(receiver.resolve(packet.src, UrmaAccess::Read).bytes == a.windows[0].bytes);
    receiver.retire();
    sender.start();
    assert(sender.finish());
}
#endif

void normal_exit(const std::string &path) {
    Device a;
    UrmaTransport sender(path, {3, 7}, 3, a.windows.data(), a.windows.size(), a.allocations(3));
    sender.retire();
    exit_peer(path, true);
    assert(sender.drained());
    sender.check_peers();
}

void peer_exit(const std::string &path, bool retired) {
    Device a;
    auto sender = a.open(path, 3);
    exit_peer(path, retired);
    sender.start();
    auto tx = sender.port();
    try {
        auto e = tx.submit(tx.engine, 0, packet);
        tx.wait(tx.engine, 0, e, 3000);
        assert(false);
    } catch (const std::runtime_error &error) {
        assert(std::string(error.what()).find("cancelled") != std::string::npos);
    }
    assert(!sender.finish());
}
}  // namespace

int main(int argc, char **argv) {
    assert(argc == 2);
    const std::string path = argv[1];
    for (auto bad :
         {UrmaRegistration{0, 1, 7, UrmaAccess::Read, 1024, 1}, UrmaRegistration{0, 2, 7, UrmaAccess::Write, 2048, 1},
          UrmaRegistration{0, 4, 7, UrmaAccess::Notify, 1025, 4}}) {
        Device dev;
        bad.address += dev.base;
        dev.windows[1] = bad;
        rejected([&] {
            dev.open(path, 3);
        });
    }
    exchange(path);
    {
        Device a, b;
        a.memory.fill(42);
        const auto before = a.memory;
        auto sender = a.open(path, 3);
        auto receiver = b.open(path, 7);
        // Only one service starts: its peer fails before publishing group readiness.
        bool awaiting = false;
        rejected([&] {
            sender.start([&] {
                awaiting = true;
                receiver.cancel();
                throw std::runtime_error("peer startup failed");
            });
        });
        assert(awaiting && a.memory == before);
    }
    {
        Device a, b;
        auto sender = a.open(path, 3);
        auto receiver = b.open(path, 7);
        auto tx = sender.port(), rx = receiver.port();
        sender.start();
        receiver.start();
        auto waiting = std::async(std::launch::async, [&] {
            rejected([&] {
                rx.wait_notify(rx.engine, 0, packet.notify, 0, 11, 30000);
            });
        });
        sender.cancel();
        waiting.get();
        rejected([&] {
            tx.submit(tx.engine, 0, packet);
        });
        assert(!sender.finish() && !receiver.finish());
    }
    queued_writes(path);
    invalid_gm(path);
    gm_and_pull(path);
    read_write_window(path);
    independent_pulls(path);
    max_gm_page_batch(path);
    unavailable_source(path);
    timeout_cancels(path, true);
    timeout_cancels(path, false);
    timeout_cancels(path, false, UrmaOperation::Read);
    drain(path, false);
    drain(path, true);
#ifdef __linux__
    mapping_failure(path);
#endif
    normal_exit(path);
    peer_exit(path, false);
    peer_exit(path, true);
    exchange(path);
    assert(access(path.c_str(), F_OK) != 0);
}
