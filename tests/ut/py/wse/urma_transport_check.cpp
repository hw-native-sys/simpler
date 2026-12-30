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
#include "urma_test_group.h"

#include <cassert>

namespace {
using Transport = wse::UrmaTransport;
using Kind = Transport::Kind;
using Phase = Transport::Phase;

Transport::Packet packet(Kind kind, uint64_t seq) { return {kind, seq, seq, {}, {}}; }

void expect(Transport &receiver, Kind kind, uint64_t seq) {
    const auto got = receiver.receive(0, kind == Kind::Reserve);
    assert(got && got->kind == kind && got->id == seq && got->sequence == seq);
}
}  // namespace

int main(int argc, char **argv) {
    assert(argc == 2);
    const std::vector<int32_t> topology{3, 7, 9, 12}, ranks{7, 3, 9};
    urma_test::Group a(argv[1], ranks, 7, topology);
    urma_test::Group b(argv[1], ranks, 3, topology);
    urma_test::Group c(argv[1], ranks, 9, topology);
    for (auto *member : {&a, &b, &c})
        member->run->await_ready();
    Transport sender(*a.run), receiver(*b.run), other(*c.run);
    assert(sender.size() == 3 && sender.device(1) == 3 && receiver.device(0) == 7);

    // The sender publishes both packets after the receiver has seen slot zero empty.
    for (auto kind : {Kind::Reserve, Kind::Ack}) {
        wse::detail::UrmaSlot slots[Transport::Depth]{};
        auto *first = wse::detail::oldest_urma_slot(slots, 2, [&](const uint32_t &target) {
            const auto seen = target;
            if (&target == &slots[0].target && !seen) {
                slots[0] = {2, 1, packet(kind, 1)};
                slots[1] = {2, 2, packet(kind, 2)};
            }
            return seen;
        });
        assert(first && first->message.sequence == 1);
    }

    // A full request queue must still leave all progress slots available.
    const auto before = sender.snapshot(), delivery = receiver.snapshot();
    for (auto kind : {Kind::Reserve, Kind::Ack}) {
        for (uint64_t seq = 1; seq <= Transport::Depth; ++seq)
            assert(sender.send(seq == 2 ? 2 : 1, packet(kind, seq)));
        assert(!sender.send(2, packet(kind, Transport::Depth + 1)));
    }
    assert(!sender.traffic_empty() && sender.snapshot() == before && receiver.snapshot() != delivery);
    for (auto kind : {Kind::Reserve, Kind::Ack}) {
        const auto credit = sender.snapshot();
        expect(receiver, kind, 1);
        assert(sender.snapshot() != credit);
        // Reusing slot zero must not overtake older messages or block on the other peer.
        assert(sender.send(1, packet(kind, Transport::Depth + 1)));
        for (uint64_t seq = 3; seq <= Transport::Depth + 1; ++seq)
            expect(receiver, kind, seq);
        expect(other, kind, 2);
    }
    assert(sender.traffic_empty());

    for (auto *endpoint : {&sender, &receiver, &other}) {
        endpoint->advance(Phase::Active);
        endpoint->advance(Phase::Retired);
    }
    assert(sender.all_retired() && sender.try_commit());
    assert(receiver.cancel());
    for (auto *endpoint : {&sender, &receiver, &other}) {
        assert(endpoint->failed() && !endpoint->try_commit());
        assert(!sender.all_quiesced());
        endpoint->advance(Phase::Quiesced);
    }
    assert(sender.all_quiesced());
}
