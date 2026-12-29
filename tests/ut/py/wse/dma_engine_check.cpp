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

#include "dma_engine.h"
#include "wse/dma_counter.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <cassert>
#include <future>
#include <string_view>

namespace {
template <typename Action>
void must_reject(Action action) {
    try {
        action();
    } catch (const std::logic_error &) {
        return;
    }
    assert(false && "invalid DMA operation was accepted");
}

void check_byte_progress() {
    using namespace wse;
    constexpr size_t bytes = 8193;
    std::array<uint8_t, bytes> src{};
    src.fill(17);
    struct {
        std::array<uint8_t, bytes + 1> payload;
        uint32_t counter;
    } dst{};
    const auto counter = reinterpret_cast<uint64_t>(&dst.counter);
    const auto from = reinterpret_cast<uint64_t>(src.data()), to = reinterpret_cast<uint64_t>(&dst);
    DmaEngine engine(0, {{from, bytes, 0, 0}, {to, sizeof(dst), 1, 0}}, {}, 1);
    DmaDescriptor slots[DmaSlotsPerCore]{};
    DmaCompletionWord done[DmaSlotsPerCore]{};
    std::promise<void> started, admitted;
    auto gate = admitted.get_future();
    engine.bind(slots, done, {}, [&](const DmaTraceEntry &e) {
        if (e.pe == 0 && e.phase == DmaPhase::Begin) {
            started.set_value();
            gate.wait();
        }
        if (e.pe == 1 && e.phase == DmaPhase::Complete) {
            // The shorter request overtakes the first after one partial copy.
            const auto copied = __atomic_load_n(&dst.counter, __ATOMIC_ACQUIRE);
            assert(copied > 0 && copied < bytes);
            assert(dst.payload[copied - 1] == 17 && dst.payload[copied] == 0);
            assert(dst.payload[bytes] == 17);
        }
    });
    const auto port = engine.port();
    auto large = port.submit(port.engine, 0, {to, from, 1, bytes, 0, 0, counter});
    started.get_future().wait();
    auto small = port.submit(port.engine, 1, {to + bytes, from, 1, 1, 0, 0});
    admitted.set_value();
    port.wait_source(port.engine, large);
    port.wait_source(port.engine, small);
    assert(dst.counter == bytes && dst.payload[bytes - 1] == 17);
    engine.unbind();
}

void check_shared_counter() {
    using namespace wse;
    constexpr size_t bytes = 8192 + 4;
    constexpr uint32_t initial = 11;
    constexpr uint32_t threshold = initial + 2 * bytes;
    std::array<uint8_t, bytes> a{}, b{};
    a.fill(11);
    b.fill(22);
    struct {
        std::array<uint8_t, bytes * 2> payload;
        uint32_t counter;
    } dst{};
    dst.counter = initial;
    const uint64_t counter = reinterpret_cast<uint64_t>(&dst.counter);
    const std::vector<SramAllocation> windows{
        {reinterpret_cast<uint64_t>(a.data()), bytes, 0, 0},
        {reinterpret_cast<uint64_t>(b.data()), bytes, 1, 0},
        {reinterpret_cast<uint64_t>(&dst), sizeof(dst), 2, 0}
    };
    DmaEngine first(0, windows, {}, 4), second(1, windows, {}, 4);
    DmaDescriptor slots[2][DmaSlotsPerCore]{};
    DmaCompletionWord done[2][DmaSlotsPerCore]{};
    must_reject([&] {
        first.bind(slots[0], done[0], {reinterpret_cast<uint64_t>(done[0] + 1), sizeof(uint32_t)});
    });
    first.bind(slots[0], done[0], {});
    second.bind(slots[1], done[1], {});
    const auto left = first.port(), right = second.port();
    std::atomic<bool> failed{false};
    auto read = std::async(std::launch::async, [&] {
        detail::wait_counter(&dst.counter, threshold, failed);
        assert(std::equal(a.begin(), a.end(), dst.payload.begin()));
        assert(std::equal(b.begin(), b.end(), dst.payload.begin() + bytes));
    });
    const auto one = left.submit(left.engine, 0, {windows[2].base, windows[0].base, 1, bytes, 0, 0, counter});
    const auto two = right.submit(right.engine, 0, {windows[2].base + bytes, windows[1].base, 1, bytes, 0, 0, counter});
    read.get();
    left.wait_source(left.engine, one);
    right.wait_source(right.engine, two);
    assert(dst.counter == threshold);
    const auto expired = std::chrono::steady_clock::now();
    // An already satisfied subscription succeeds even at the deadline.
    detail::wait_counter(&dst.counter, threshold, failed, expired);
    try {
        detail::wait_counter(&dst.counter, threshold + 1, failed, expired);
        assert(false && "unsatisfied counter returned success after its deadline");
    } catch (const std::runtime_error &error) {
        assert(std::string_view(error.what()).find("timed out") != std::string_view::npos);
    }
    failed = true;
    try {
        detail::wait_counter(&dst.counter, threshold + 1, failed);
        assert(false && "cancelled counter wait returned success");
    } catch (const std::runtime_error &error) {
        assert(std::string_view(error.what()).find("cancelled") != std::string_view::npos);
    }
    first.unbind();
    second.unbind();
}
void check_batcher_dma() {
    using namespace wse;
    std::array<uint8_t, 1024> batcher{}, sram{}, gm{}, public_src{}, public_dst{};
    for (size_t i = 0; i < batcher.size(); ++i)
        batcher[i] = static_cast<uint8_t>(i % 251 + 1);
    public_src.fill(37);
    const uint64_t staging = reinterpret_cast<uint64_t>(batcher.data());
    const uint64_t local_sram = reinterpret_cast<uint64_t>(sram.data());
    const uint64_t local_gm = reinterpret_cast<uint64_t>(gm.data());
    const uint64_t public_from = reinterpret_cast<uint64_t>(public_src.data());
    const uint64_t public_to = reinterpret_cast<uint64_t>(public_dst.data());

    // Occupy every public PE ticket and park the public DMA worker mid-copy.
    // Batcher traffic must still progress without either resource.
    DmaEngine ordinary(0, {{public_from, public_src.size(), 0, 0}, {public_to, public_dst.size(), 1, 0}}, {}, 1);
    DmaDescriptor public_slots[DmaSlotsPerCore]{};
    DmaCompletionWord public_done[DmaSlotsPerCore]{};
    std::promise<void> public_begun, public_resume;
    auto public_gate = public_resume.get_future();
    ordinary.bind(public_slots, public_done, {}, [&](const DmaTraceEntry &entry) {
        if (entry.phase == DmaPhase::Begin && entry.transfer.dst == public_to) {
            public_begun.set_value();
            public_gate.wait();
        }
    });
    const auto port = ordinary.port();
    std::array<DmaEvent, DmaSlotsPerCore> public_events{};
    for (uint32_t i = 0; i < public_events.size(); ++i) {
        public_events[i] =
            port.submit(port.engine, i / DmaSlotsPerPe, {public_to + i * 8, public_from + i * 8, 1, 8, 0, 0});
        if (!i) public_begun.get_future().wait();
    }

    BatcherDmaEngine internal({staging, batcher.size()}, {{local_sram, sram.size()}, {local_gm, gm.size()}});
    std::atomic<uint32_t> wakes{0};
    internal.bind([&] {
        ++wakes;
    });
    std::array<DmaEvent, 8> received{};
    for (uint32_t i = 0; i < received.size(); ++i) {
        // Cover both legal destination memory types and leave holes in each
        // destination. The source pitch is deliberately different.
        const auto destination = (i % 2 ? local_gm : local_sram) + i * 64;
        const auto event = internal.submit({destination, staging + i * 64, 2, 8, 12, 16});
        assert(event);
        received[i] = *event;
    }
    internal.drain();
    assert(wakes == received.size());
    assert(!port.test(port.engine, public_events[0]));
    const DmaTransfer next{local_gm + 512, staging + 512, 1, 16, 0, 0};
    // Completion alone does not recycle the internal ticket.
    assert(!internal.submit(next));
    for (uint32_t i = 0; i < received.size(); ++i) {
        assert(internal.test(received[i]));
        const auto &destination = i % 2 ? gm : sram;
        for (uint32_t j = 0; j < 8; ++j) {
            assert(destination[i * 64 + j] == batcher[i * 64 + j]);
            assert(destination[i * 64 + 16 + j] == batcher[i * 64 + 12 + j]);
            assert(destination[i * 64 + 8 + j] == 0);
            assert(destination[i * 64 + 24 + j] == 0);
        }
    }
    must_reject([&] {
        internal.test(public_events[0]);
    });
    must_reject([&] {
        port.test(port.engine, received[0]);
    });

    // The converse: the public DMA can complete while every Batcher ticket is retained.
    public_resume.set_value();
    for (const auto event : public_events)
        port.wait_source(port.engine, event);
    assert(std::equal(public_src.begin(), public_src.begin() + public_events.size() * 8, public_dst.begin()));
    assert(!internal.submit(next));
    ordinary.unbind();

    for (const auto event : received)
        internal.release(event);
    must_reject([&] {
        internal.test(received[0]);
    });
    must_reject([&] {
        internal.release(received[0]);
    });
    // The private DMA port rejects kernel-facing or out-of-region transfers.
    must_reject([&] {
        internal.submit({staging, local_sram, 1, 4, 0, 0});
    });
    must_reject([&] {
        internal.submit({public_to, staging, 1, 4, 0, 0});
    });
    must_reject([&] {
        internal.submit({local_gm, staging + batcher.size() - 1, 1, 4, 0, 0});
    });
    must_reject([&] {
        internal.submit({local_gm, staging, 2, 8, 8, 4});
    });
    must_reject([&] {
        internal.submit({local_gm, staging, 1, 4, 0, 0, local_gm + 4});
    });

    // Unbind drains an already accepted receive without needing a PE event
    // release, then invalidates its ticket before the next run binds.
    const auto pending = internal.submit(next);
    assert(pending);
    internal.unbind();
    assert(std::equal(batcher.begin() + 512, batcher.begin() + 528, gm.begin() + 512));
    must_reject([&] {
        internal.test(*pending);
    });
    must_reject([&] {
        internal.submit(next);
    });
    internal.bind([&] {
        ++wakes;
    });
    const auto reused = internal.submit({local_gm + 528, staging + 528, 1, 16, 0, 0});
    assert(reused && reused->slot == pending->slot && reused->id != pending->id);
    must_reject([&] {
        internal.test(*pending);
    });
    internal.drain();
    internal.release(*reused);
    assert(wakes == received.size() + 2);
    internal.clear_observer();
    const auto detached = internal.submit({local_gm + 544, staging + 544, 1, 16, 0, 0});
    assert(detached);
    internal.unbind();
    assert(wakes == received.size() + 2);
    assert(std::equal(batcher.begin() + 528, batcher.begin() + 560, gm.begin() + 528));
}
}  // namespace

int main() {
    check_byte_progress();
    check_shared_counter();
    check_batcher_dma();
    using namespace wse;
    std::array<uint8_t, 32> src{}, foreign{};
    alignas(uint32_t) std::array<uint8_t, 32> peer{};
    struct {
        std::array<uint8_t, 32> payload;
        uint32_t counters[2];
    } receiver{};
    auto &dst = receiver.payload;
    auto *notices = receiver.counters;
    std::array<uint8_t, 64> gm{};
    dst.fill(0xff);
    for (size_t i = 0; i < src.size(); ++i)
        src[i] = i;
    for (size_t i = 0; i < gm.size(); ++i)
        gm[i] = 100 + i;
    const uint64_t from = reinterpret_cast<uint64_t>(src.data());
    const uint64_t to = reinterpret_cast<uint64_t>(dst.data());
    const std::vector<SramAllocation> windows{
        {from, src.size(), 0, 8},
        {to, sizeof(receiver), 1, 8},
        {reinterpret_cast<uint64_t>(peer.data()), peer.size(), 3, 11},
        {reinterpret_cast<uint64_t>(foreign.data()), foreign.size(), 4, 12}
    };
    // Adjacent 32-byte home and peer domains share one host mapping.
    const MemoryWindow home_gm{reinterpret_cast<uint64_t>(gm.data()), gm.size() / 2};
    DmaEngine engine(1, windows, home_gm, 4);
    auto port = engine.port();
    DmaDescriptor slots[DmaSlotsPerCore]{};
    DmaCompletionWord done[DmaSlotsPerCore]{};
    const auto notify = reinterpret_cast<uint64_t>(notices);

    // A cannot start its first row until B is admitted. Suspend the engine after B's
    // publication so that the consumer can inspect both events before A completes.
    std::promise<void> a_begun, admit_b, b_finished, resume_a;
    auto a_gate = admit_b.get_future();
    auto b_gate = resume_a.get_future();
    engine.bind(slots, done, {}, [&](const DmaTraceEntry &e) {
        if (e.pe == 2 && e.phase == DmaPhase::Begin) {
            a_begun.set_value();
            a_gate.wait();
        }
        if (e.pe == 3 && e.phase == DmaPhase::Complete) {
            assert(e.src_core == 0 && e.core == 1 && e.dst_offset == 24);
            b_finished.set_value();
            b_gate.wait();
        }
    });

    const DmaTransfer a{to, from, 3, 4, 8, 6, notify};
    DmaTransfer invalid = a;
    invalid.rows = UINT64_MAX;
    invalid.dst_stride_bytes = 0;
    must_reject([&] {
        port.submit(port.engine, 2, invalid);
    });
    invalid = a;
    invalid.src_stride_bytes = UINT64_MAX;
    must_reject([&] {
        port.submit(port.engine, 2, invalid);
    });
    invalid = a;
    invalid.dst = to + 31;
    must_reject([&] {
        port.submit(port.engine, 2, invalid);
    });
    invalid = a;
    invalid.notify_address += 1;
    must_reject([&] {
        port.submit(port.engine, 2, invalid);
    });
    invalid = a;
    invalid.src = to;
    must_reject([&] {
        port.submit(port.engine, 2, invalid);
    });

    const auto first = port.submit(port.engine, 2, a);
    a_begun.get_future().wait();
    const auto second = port.submit(port.engine, 3, {to + 24, from + 20, 1, 4, 0, 0, notify + 4});
    assert(!port.test(port.engine, first));
    admit_b.set_value();
    b_finished.get_future().wait();
    assert(port.test(port.engine, second) && !port.test(port.engine, first));
    assert(__atomic_load_n(notices + 1, __ATOMIC_ACQUIRE) == 4);
    assert(__atomic_load_n(notices, __ATOMIC_ACQUIRE) == 4);
    for (size_t i = 0; i < 4; ++i)
        assert(dst[24 + i] == src[20 + i]);

    port.wait_source(port.engine, second);
    must_reject([&] {
        port.test(port.engine, second);
    });
    resume_a.set_value();
    port.wait_source(port.engine, first);
    assert(__atomic_load_n(notices, __ATOMIC_ACQUIRE) == 12);
    for (size_t row = 0; row < 3; ++row) {
        for (size_t i = 0; i < 4; ++i)
            assert(dst[6 * row + i] == src[8 * row + i]);
        assert(dst[6 * row + 4] == 0xff && dst[6 * row + 5] == 0xff);
    }
    must_reject([&] {
        port.wait_source(port.engine, first);
    });
    engine.unbind();
    engine.unbind();

    engine.bind(slots, done, {}, [&](const DmaTraceEntry &e) {
        assert(e.src_core == GLOBAL_MEMORY && e.src_offset == 12 && e.dst_offset == 0);
    });
    auto prefetch = a;
    prefetch.src = home_gm.base + 12;  // The last strided row ends at the home domain's last byte.
    invalid = prefetch;
    ++invalid.src;
    must_reject([&] {
        port.submit(port.engine, 2, invalid);
    });
    invalid.src = home_gm.base + home_gm.bytes;
    must_reject([&] {
        port.submit(port.engine, 2, invalid);
    });
    const auto reused = port.submit(port.engine, 2, prefetch);
    assert(reused.slot == first.slot && reused.id != first.id);
    must_reject([&] {
        port.test(port.engine, first);
    });
    DmaEngine other(1, windows, {}, 4);
    auto other_port = other.port();
    must_reject([&] {
        other_port.test(other_port.engine, reused);
    });
    engine.unbind();
    assert(done[reused.slot] == reused.id);
    for (size_t row = 0; row < prefetch.rows; ++row) {
        for (size_t i = 0; i < prefetch.row_bytes; ++i)
            assert(dst[row * prefetch.dst_stride_bytes + i] == gm[12 + row * prefetch.src_stride_bytes + i]);
        assert(dst[row * prefetch.dst_stride_bytes + 4] == 0xff && dst[row * prefetch.dst_stride_bytes + 5] == 0xff);
    }
    engine.bind(slots, done, {});
    peer[0] = 91;
    auto pull = port.submit(port.engine, 0, {to, windows[2].base, 1, 4, 0, 0, notify});
    port.wait_source(port.engine, pull);
    assert(dst[0] == 91 && notices[0] == 28);

    must_reject([&] {
        port.submit(port.engine, 0, {to, windows[3].base, 1, 4, 0, 0});
    });
    must_reject([&] {
        port.submit(port.engine, 0, {to, windows[3].base, 1, 4, 0, 0, notify});
    });
    assert(notices[0] == 28);
    DmaTransfer edge{to + 28, from + src.size() - 4, 1, 4, 4, 4};
    auto beyond = edge;
    ++beyond.src;
    must_reject([&] {
        port.submit(port.engine, 3, beyond);
    });
    beyond = edge;
    beyond.dst = to + sizeof(receiver) - 3;
    must_reject([&] {
        port.submit(port.engine, 3, beyond);
    });
    const auto edge_event = port.submit(port.engine, 3, edge);
    port.wait_source(port.engine, edge_event);
    engine.unbind();
    for (size_t i = 28; i < 32; ++i)
        assert(dst[i] == src[src.size() - 32 + i]);

    // The same descriptor used for the pull above now runs on its producer.
    DmaEngine producer(0, windows, home_gm, 4);
    auto sender = producer.port();
    dst.fill(0xff);
    notices[0] = 0;
    producer.bind(slots, done, {}, [&](const DmaTraceEntry &e) {
        assert(e.core == 0 && e.src_core == 0 && e.src_device == 8);
        assert(e.dst_core == 1 && e.dst_device == 8 && e.dst_offset == 0);
    });
    const auto reject = [&](DmaTransfer transfer) {
        must_reject([&] {
            sender.submit(sender.engine, 0, transfer);
        });
    };
    reject({from, from, 1, 4, 0, 0});
    reject({to, home_gm.base, 1, 4, 0, 0});
    reject({home_gm.base, from, 1, 4, 0, 0});
    reject({to, windows[2].base, 1, 4, 0, 0});
    reject({windows[2].base, from, 1, 4, 0, 0, notify});
    reject({windows[3].base, from, 1, 4, 0, 0});
    reject({to + sizeof(receiver) - 9, from, 2, 4, 8, 6});
    reject({to, from, 2, 4, 8, 3});
    reject({windows[2].base, from, 1, 4, 0, 0, windows[2].base + 32});
    reject({to, from, 1, 4, 0, 0, to});
    reject({to, from, 2, 3, 4, 7, to + 4});  // Last counter byte overlaps row two.
    reject({to, from, 1, 4, 0, 0, from});
    reject({to, from, 1, 4, 0, 0, to + sizeof(receiver)});
    const auto pushed = sender.submit(sender.engine, 0, a);
    sender.wait_source(sender.engine, pushed);
    assert(__atomic_load_n(notices, __ATOMIC_ACQUIRE) == 12);
    for (size_t i = 0; i < dst.size(); ++i)
        assert(dst[i] == (i < 18 && i % 6 < 4 ? src[i / 6 * 8 + i % 6] : 0xff));
    const auto reused_push = sender.submit(sender.engine, 0, a);
    assert(reused_push.slot == pushed.slot && reused_push.id != pushed.id);
    must_reject([&] {
        sender.test(sender.engine, pushed);
    });
    sender.wait_source(sender.engine, reused_push);
    assert(notices[0] == 24);
    producer.unbind();
    producer.bind(slots, done, {}, [&](const DmaTraceEntry &e) {
        assert(e.src_device == 8 && e.src_core == 0 && e.dst_device == 11 && e.dst_core == 1);
    });
    auto remote = sender.submit(sender.engine, 0, {windows[2].base, from, 2, 4, 8, 8, windows[2].base + 16});
    sender.wait_source(sender.engine, remote);
    uint32_t bytes = 0;
    std::memcpy(&bytes, peer.data() + 16, sizeof(bytes));
    assert(bytes == 8 && peer[0] == 0 && peer[11] == 11);
    producer.unbind();
}
