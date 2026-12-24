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
#include "wse/write_notify.h"
#include <array>
#include <cassert>
#include <stdexcept>
#include <vector>

namespace {
using namespace wse;

template <class F>
void must_reject(F operation) {
    try {
        operation();
    } catch (const std::logic_error &) {
        return;
    }
    assert(false && "accepted malformed WriteWithNotify request");
}

void check_split() {
    const DmaTransfer strided{0x1000, 0x2000, 4, 128, 144, 160, 0x1400};
    assert(write_notify_bytes(strided) == 512);
    uint32_t segments = 0;
    for_each_write_notify_segment(strided, [&](const DmaTransfer &segment) {
        assert(segment.rows == 1 && segment.row_bytes == 128);
        assert(segment.src == 0x2000 + 144 * segments && segment.dst == 0x1000 + 160 * segments);
        assert(segment.notify_address == 0x1400);
        ++segments;
    });
    assert(segments == 4);
    for (const uint64_t limit : {uint64_t{0}, (uint64_t{1} << 32) + 1})
        must_reject([&] {
            for_each_write_notify_segment(
                strided,
                [](DmaTransfer) {
                    assert(false);
                },
                limit
            );
        });
    assert(write_notify_bytes({0x1000, 0x2000, 2, 8, 0, 16, 0x1008}) == 16);
    assert(write_notify_bytes({0x1000, 0x2000, 1, 8, UINT64_MAX, UINT64_MAX, 0x1008}) == 8);
    auto reject = [](DmaTransfer invalid) {
        must_reject([&] {
            for_each_write_notify_segment(invalid, [](const DmaTransfer &) {
                assert(false && "submitted a prefix of a malformed transfer");
            });
        });
    };
    reject({0x1000, 0x2000, 1, 0, 0, 0, 0x1008});
    reject({0x1000, 0x2000, 0, 8, 0, 0, 0x1008});
    reject({0x1000, 0x2000, 4, 8, 16, 7, 0x1100});
    reject({0x1000, 0x2000, 4, 8, UINT64_MAX, 16, 0x1100});
    reject({0x1000, 0x2000, 4, 8, 16, UINT64_MAX, 0x1100});
    reject({0x1000, 0x2000, 2, 8, 16, 16, 0x1014});
    reject({0x1000, 0x2000, 2, 8, 16, 16, 0x2014});
    reject({0x1000, 0x2000, 1, 8, 0, 0, 0});
    reject({0x1000, 0x2000, 1, 8, 0, 0, 0x1009});
    reject({UINT64_MAX - 2, 0x2000, 1, 8, 0, 0, 0x1008});
    reject({0x1000, 0x2000, uint64_t{1} << 32, 1, 1, 1, 0x1008});
}

void check_notifications() {
    std::array<uint8_t, 192> src{};
    for (unsigned i = 0; i < src.size(); ++i)
        src[i] = i;
    struct {
        std::array<uint8_t, 192> data;
        uint32_t counter;
    } dst{};
    const auto from = reinterpret_cast<uint64_t>(src.data());
    const auto to = reinterpret_cast<uint64_t>(&dst);
    const auto counter = reinterpret_cast<uint64_t>(&dst.counter);
    DmaEngine engine(0, {{from, src.size(), 0, 0}, {to, sizeof(dst), 1, 0}}, {}, 1);
    DmaDescriptor slots[DmaSlotsPerCore]{};
    DmaCompletionWord words[DmaSlotsPerCore]{};
    engine.bind(slots, words, {});
    const auto port = engine.port();
    const DmaTransfer transfer{to, from, 1, 192, 0, 0, counter};
    std::vector<DmaTransfer> pieces;
    for_each_write_notify_segment(
        transfer,
        [&](DmaTransfer part) {
            pieces.push_back(part);
        },
        128
    );
    assert(pieces.size() == 2 && pieces[0].row_bytes == 128 && pieces[1].row_bytes == 64);
    auto send = [&](size_t index) {
        auto event = port.submit(port.engine, 0, pieces[index]);
        assert(port.has_tickets(port.engine, 0));
        port.wait_source(port.engine, event);
        assert(!port.has_tickets(port.engine, 0));
    };
    for (size_t round = 0; round < 2; ++round) {
        dst.data.fill(0xff);
        const auto first = 1 - round;
        send(first);
        assert(dst.counter == round * 192 + pieces[first].row_bytes);
        send(round);
        assert(dst.data == src && dst.counter == (round + 1) * 192);
    }
    dst.data.fill(0xff);
    const DmaTransfer strided{to, from, 4, 32, 40, 48, counter};
    for_each_write_notify_segment(strided, [&](DmaTransfer row) {
        auto event = port.submit(port.engine, 0, row);
        port.wait_source(port.engine, event);
    });
    assert(dst.counter == 512);
    for (size_t i = 0; i < dst.data.size(); ++i) {
        const auto col = i % 48;
        assert(dst.data[i] == (col < 32 ? src[(i / 48) * 40 + col] : 0xff));
    }
    engine.unbind();
}
}  // namespace

int main() {
    check_split();
    check_notifications();
}
