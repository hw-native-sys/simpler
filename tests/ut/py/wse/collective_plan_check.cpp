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
#include "common/orchestration/collective_plan.h"
#include <cassert>
#include <vector>
namespace hc {
#include "operators/hc_ffn/kernels/orchestration/layout.h"
}
namespace wo {
#include "operators/wo_input/kernels/orchestration/layout.h"
}

using namespace dsv41::orchestration;

template <class F>
void rejects(F call) {
    try {
        call();
    } catch (const std::invalid_argument &) {
        return;
    }
    assert(false);
}

void check_hc() {
    namespace l = hc::layout;
    static_assert(l::WORKSPACE == l::NORM + 1024);
    static_assert(l::STATISTICS == l::WORKSPACE && l::WORK >= l::STATISTICS + 1024);
    static_assert(l::PRE_NORM >= l::WORK + 2048 && l::TABLE >= l::PRE_NORM + 1024);
    unsigned next = l::STATISTICS + 1024;
    for (unsigned field = 0; field < 3; ++field) {
        assert(l::ACTIVATION_OFFSETS[field] == next);
        next += l::ACTIVATION_BYTES[field];
    }
    assert(next <= l::WORK);
    rejects([] {
        frame_offset(0, l::REQUIRED, 0, l::REQUIRED - 1, l::REQUIRED, l::ALIGNMENT, l::WORKSPACE);
    });
    std::array<Placement, 80> members{};
    constexpr unsigned devices[] = {3, 0, 2, 1};
    for (unsigned i = 0; i < 80; ++i)
        members[i] = {devices[i % 4], 29 - i / 4, 128 * (i + 1)};
    std::array<uint8_t *, 80> frames{};
    std::vector<uint8_t> frame(l::REQUIRED);
    frames[0] = frame.data();
    auto prepare = [&] {
        prepare_tables<80, 4>(members, frames, l::TABLE, l::READY, l::REQUIRED, l::buffer);
    };
    prepare();
    for (unsigned lane = 0; lane < 4; ++lane) {
        auto *table = frame.data() + l::TABLE + lane * l::TABLE_STRIDE;
        for (unsigned i = 0; i < 80; ++i) {
            uint32_t index;
            std::memcpy(&index, table + i * 4, 4);
            assert(index == 4 * (devices[i % 4] * 20 + 19 - i / 4) + lane);
            auto expected = l::buffer(128 * (i + 1), lane);
            assert(std::memcmp(table + 80 * 4 + i * sizeof(expected), &expected, sizeof(expected)) == 0);
        }
    }
    frame[l::TABLE] = 123;
    frame[l::NOTIFY] = 42;
    prepare();
    assert(frame[l::TABLE] == 123 && frame[l::NOTIFY] == 42);
    members[1] = members[0];
    frame[l::READY] = 0;
    rejects(prepare);
}

void check_wo() {
    namespace l = wo::layout;
    static_assert(l::WORKSPACE == l::SCALES + 1024);
    static_assert(l::PACKET == l::WORKSPACE && l::ROTATION >= l::PACKET + l::PAYLOAD);
    static_assert(l::GATHERED >= l::ROTATION + 2048 && l::TABLE >= l::GATHERED + l::RANKS * l::PAYLOAD);
    std::array<Placement, 16> members{};
    std::array<uint8_t *, 16> frames{};
    std::vector<uint8_t> storage(16 * l::REQUIRED);
    for (unsigned i = 0; i < 16; ++i) {
        members[i] = {0, 15 - i, 128 * i};
        frames[i] = storage.data() + i * l::REQUIRED;
    }
    prepare_tables<8, 1>(members, frames, l::TABLE, l::READY, l::REQUIRED, l::buffer);
    for (unsigned i = 0; i < 16; ++i) {
        auto *table = frames[i] + l::TABLE;
        for (unsigned rank = 0; rank < 8; ++rank) {
            unsigned peer = i / 8 * 8 + rank;
            uint32_t index;
            std::memcpy(&index, table + rank * 4, 4);
            assert(index == (15 - peer) * 4);
            auto expected = l::buffer(128 * peer, 0);
            assert(std::memcmp(table + 8 * 4 + rank * sizeof(expected), &expected, sizeof(expected)) == 0);
        }
    }
}

int main() {
    constexpr uint32_t budget = 1024 * 1024, io = hc::layout::WORKSPACE;
    assert(frame_offset(0, io + budget, 0, io + budget, io + budget, 64, io) == 0);
    try {
        frame_offset(0, io + budget, 0, io + budget, io + budget + 1, 64, io);
        assert(false);
    } catch (const std::invalid_argument &error) {
        assert(std::string(error.what()).find("required 1048577 bytes, available 1048576 bytes") != std::string::npos);
    }
    assert(frame_offset(1024, 512, 1152, 384, 384, 64, 0) == 128);
    rejects([] {
        frame_offset(1024, 512, 1152, 383, 384, 64, 0);
    });
    rejects([] {
        frame_offset(1024, 512, 1152, 385, 384, 64, 0);
    });
    rejects([] {
        frame_offset(1024, 512, 1025, 384, 384, 64, 0);
    });
    check_hc();
    check_wo();
}
