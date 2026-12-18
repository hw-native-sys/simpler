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
#include <array>
#include <cassert>
#include <future>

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
}  // namespace

int main() {
    using namespace wse;
    std::array<uint8_t, 32> src{}, dst{}, peer{}, foreign{};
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
        {to, dst.size(), 1, 8},
        {reinterpret_cast<uint64_t>(peer.data()), peer.size(), 3, 11},
        {reinterpret_cast<uint64_t>(foreign.data()), foreign.size(), 4, 12}
    };
    // Adjacent 32-byte home and peer domains share one host mapping.
    const MemoryWindow home_gm{reinterpret_cast<uint64_t>(gm.data()), gm.size() / 2};
    DmaEngine engine(1, windows, home_gm, 4);
    auto port = engine.port();
    DmaDescriptor slots[DmaSlotsPerCore]{};
    DmaCompletionWord done[DmaSlotsPerCore]{};
    uint32_t notices[2]{};
    const auto notify = reinterpret_cast<uint64_t>(notices);

    // A cannot start its first row until B is admitted. Suspend the engine after B's
    // publication so that the consumer can inspect both events before A completes.
    std::promise<void> a_begun, admit_b, b_finished, resume_a;
    auto a_gate = admit_b.get_future();
    auto b_gate = resume_a.get_future();
    engine.bind(slots, done, {notify, sizeof(notices)}, [&](const DmaTraceEntry &e) {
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

    const DmaTransfer a{to, from, 3, 4, 8, 6, notify, 7};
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
    const auto second = port.submit(port.engine, 3, {to + 24, from + 20, 1, 4, 0, 0, notify + 4, 9});
    assert(!port.test(port.engine, first));
    must_reject([&] {
        port.release(port.engine, first);
    });
    admit_b.set_value();
    b_finished.get_future().wait();
    assert(port.test(port.engine, second) && !port.test(port.engine, first));
    assert(__atomic_load_n(notices + 1, __ATOMIC_ACQUIRE) == 9);
    assert(__atomic_load_n(notices, __ATOMIC_ACQUIRE) == 0);
    for (size_t i = 0; i < 4; ++i)
        assert(dst[24 + i] == src[20 + i]);

    port.release(port.engine, second);
    must_reject([&] {
        port.test(port.engine, second);
    });
    resume_a.set_value();
    port.wait(port.engine, first);
    assert(__atomic_load_n(notices, __ATOMIC_ACQUIRE) == 7);
    for (size_t row = 0; row < 3; ++row) {
        for (size_t i = 0; i < 4; ++i)
            assert(dst[6 * row + i] == src[8 * row + i]);
        assert(dst[6 * row + 4] == 0xff && dst[6 * row + 5] == 0xff);
    }
    port.release(port.engine, first);
    engine.unbind();
    engine.unbind();

    engine.bind(slots, done, {notify, sizeof(notices)}, [&](const DmaTraceEntry &e) {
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
    peer.fill(42);
    dst.fill(0xff);
    unsigned seen = 0;
    engine.bind(slots, done, {notify, sizeof(notices)}, [&](const DmaTraceEntry &e) {
        assert(e.src_device == 11 && e.src_core == 1 && e.core == 1 && e.src_offset == 3 && e.dst_offset == 2);
        ++seen;
    });
    const DmaTransfer remote{to + 2, reinterpret_cast<uint64_t>(peer.data()) + 3, 2, 4, 8, 6, notify, 17};
    const auto unchanged = dst;
    for (unsigned kind = 0; kind < 5; ++kind) {
        auto invalid_remote = remote;
        if (kind == 0) invalid_remote.src = reinterpret_cast<uint64_t>(foreign.data());
        if (kind == 1) invalid_remote.src = reinterpret_cast<uint64_t>(peer.data()) + peer.size() - 3;
        if (kind == 2) invalid_remote.dst = reinterpret_cast<uint64_t>(peer.data());
        if (kind == 3) invalid_remote.notify_address = reinterpret_cast<uint64_t>(peer.data());
        if (kind == 4) invalid_remote.src = to;
        must_reject([&] {
            port.submit(port.engine, 0, invalid_remote);
        });
        assert(dst == unchanged && seen == 0);
    }
    const auto remote_event = port.submit(port.engine, 0, remote);
    port.wait(port.engine, remote_event);
    port.release(port.engine, remote_event);
    engine.unbind();
    assert(seen == 3);
    assert(notices[0] == 17);
    for (size_t i = 0; i < 32; ++i)
        assert(dst[i] == ((i >= 2 && i < 6) || (i >= 8 && i < 12) ? 42 : 0xff));
    engine.bind(slots, done, {notify, sizeof(notices)}, [&](const DmaTraceEntry &e) {
        assert(e.src_device == 11 && e.src_core == 1 && e.src_offset == 28 && e.dst_offset == 28);
    });
    DmaTransfer edge{to + 28, reinterpret_cast<uint64_t>(peer.data()) + 28, 1, 4, 4, 4};
    auto beyond = edge;
    ++beyond.src;
    must_reject([&] {
        port.submit(port.engine, 3, beyond);
    });
    beyond = edge;
    ++beyond.dst;
    must_reject([&] {
        port.submit(port.engine, 3, beyond);
    });
    const auto edge_event = port.submit(port.engine, 3, edge);
    port.wait(port.engine, edge_event);
    port.release(port.engine, edge_event);
    engine.unbind();
    for (size_t i = 28; i < 32; ++i)
        assert(dst[i] == 42);
    DmaEngine narrow(1, windows, home_gm, 3);
    narrow.bind(slots, done, {notify, sizeof(notices)});
    auto narrow_port = narrow.port();
    must_reject([&] {
        narrow_port.submit(narrow_port.engine, 0, remote);
    });
    narrow.unbind();

    // The same descriptor used for the pull above now runs on its producer.
    DmaEngine producer(0, windows, home_gm, 4);
    auto sender = producer.port();
    dst.fill(0xff);
    notices[0] = 0;
    producer.bind(slots, done, {notify, sizeof(notices)}, [&](const DmaTraceEntry &e) {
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
    reject({windows[3].base, from, 1, 4, 0, 0});
    reject({to + 23, from, 2, 4, 8, 6});
    reject({to, from, 2, 4, 8, 3});
    reject({to, from, 1, 4, 0, 0, to, 1});
    const auto pushed = sender.submit(sender.engine, 0, a);
    sender.wait(sender.engine, pushed);
    assert(__atomic_load_n(notices, __ATOMIC_ACQUIRE) == 7);
    for (size_t i = 0; i < dst.size(); ++i)
        assert(dst[i] == (i < 18 && i % 6 < 4 ? src[i / 6 * 8 + i % 6] : 0xff));
    sender.release(sender.engine, pushed);
    const auto reused_push = sender.submit(sender.engine, 0, a);
    assert(reused_push.slot == pushed.slot && reused_push.id != pushed.id);
    must_reject([&] {
        sender.test(sender.engine, pushed);
    });
    sender.wait(sender.engine, reused_push);
    sender.release(sender.engine, reused_push);
    producer.unbind();

    // The same packet selects different destination offsets at two receivers.
    producer.bind(slots, done, {notify, sizeof(notices)});
    constexpr DmaTag local_tags[] = {{18, 4}};
    constexpr DmaTag peer_tags[] = {{18, 16}};
    constexpr uint64_t capacities[] = {8};
    const DmaReceiver routes[] = {
        {8, 1, 0, local_tags, capacities, 1, nullptr, {12, 8}},
        {11, 1, 0, peer_tags, capacities, 1, nullptr, {24, 8}},
        {8, 1, 1, peer_tags, capacities, 1, nullptr, {}}
    };
    const DmaPush packet{8, 1, 0, 18, false, 4, from, 4};
    auto tagged = [&](DmaPush request) {
        const auto token = sender.push(sender.engine, 0, request, {routes, std::size(routes)});
        assert(token.id);
        sender.wait(sender.engine, token);
        sender.release(sender.engine, token);
    };
    tagged(packet);
    auto cross = packet;
    cross.device = 11;
    tagged(cross);
    cross.inbox = true;
    tagged(cross);
    auto other_group = packet;
    other_group.group_id = 1;
    tagged(other_group);
    for (size_t i = 0; i < 4; ++i)
        assert(dst[8 + i] == src[i] && dst[20 + i] == src[i] && peer[20 + i] == src[i] && peer[28 + i] == src[i]);
    other_group.inbox = true;
    must_reject([&] {
        tagged(other_group);
    });
    auto bad_packet = packet;
    bad_packet.tag_id = 19;
    must_reject([&] {
        tagged(bad_packet);
    });
    bad_packet = packet;
    bad_packet.group_id = 2;
    must_reject([&] {
        tagged(bad_packet);
    });
    bad_packet = packet;
    bad_packet.displacement = 5;
    must_reject([&] {
        tagged(bad_packet);
    });
    auto outside = routes[0];
    const uint64_t overflow = UINT64_MAX;
    outside.origin = &overflow;
    must_reject([&] {
        sender.push(sender.engine, 0, packet, {&outside, 1});
    });
    producer.unbind();
}
