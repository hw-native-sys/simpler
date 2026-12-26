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
    static_assert(l::IO_BYTES == l::NORM + 1024);
    static_assert(l::STATISTICS == 64 && l::WORK >= l::STATISTICS + 1024);
    static_assert(l::PRE_NORM >= l::WORK + 2048 && l::TABLE >= l::PRE_NORM + 1024);
    unsigned next = l::STATISTICS + 1024;
    for (unsigned field = 0; field < 3; ++field) {
        assert(l::ACTIVATION_OFFSETS[field] == next);
        next += l::ACTIVATION_BYTES[field];
    }
    assert(next <= l::WORK);
    rejects([] {
        frame_offset(0, l::REQUIRED, 0, l::REQUIRED - 1, l::REQUIRED, l::ALIGNMENT);
    });
    std::array<Placement, 80> members{};
    constexpr unsigned devices[] = {3, 0, 2, 1};
    for (unsigned i = 0; i < 80; ++i)
        members[i] = {devices[i % 4], 29 - i / 4, 128 * (i + 1)};
    std::array<uint8_t *, 80> frames{};
    std::vector<uint8_t> frame(l::REQUIRED);
    frames[0] = frame.data();
    auto prepare = [&] {
        prepare_tables<80>(members, frames, l::TABLE, l::READY, l::REQUIRED, l::buffer);
    };
    prepare();
    static_assert(l::PAYLOAD == 2048 && l::COUNTERS == 13);
    const auto *table = frame.data() + l::TABLE;
    wse::CollectiveGroup<80> group{};
    std::memcpy(&group, table, sizeof(group));
    assert(group.rank() == 0);
    for (unsigned i = 0; i < group.size(); ++i) {
        assert(group.member(i).device_id == devices[i % 4] && group.member(i).core_id == 29 - i / 4);
        auto expected = l::buffer(128 * (i + 1));
        assert(std::memcmp(table + sizeof(group) + i * sizeof(expected), &expected, sizeof(expected)) == 0);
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
    static_assert(l::IO_BYTES == l::SCALES + 1024);
    static_assert(l::PACKET == 64 && l::ROTATION >= l::PACKET + l::PAYLOAD);
    static_assert(l::GATHERED >= l::ROTATION + 2048 && l::TABLE >= l::GATHERED + l::RANKS * l::PAYLOAD);
    std::array<Placement, 16> members{};
    std::array<uint8_t *, 16> frames{};
    std::vector<uint8_t> storage(16 * l::REQUIRED);
    for (unsigned i = 0; i < 16; ++i) {
        members[i] = {0, 15 - i, 128 * i};
        frames[i] = storage.data() + i * l::REQUIRED;
    }
    prepare_tables<8>(members, frames, l::TABLE, l::READY, l::REQUIRED, l::buffer);
    for (unsigned i = 0; i < 16; ++i) {
        auto *table = frames[i] + l::TABLE;
        wse::CollectiveGroup<8> group{};
        std::memcpy(&group, table, sizeof(group));
        assert(group.rank() == i % 8);
        for (unsigned rank = 0; rank < group.size(); ++rank) {
            unsigned peer = i / 8 * 8 + rank;
            assert(group.member(rank).device_id == 0 && group.member(rank).core_id == 15 - peer);
            auto expected = l::buffer(128 * peer);
            assert(std::memcmp(table + sizeof(group) + rank * sizeof(expected), &expected, sizeof(expected)) == 0);
        }
    }
}

int main() {
    constexpr uint32_t budget = 1024 * 1024;
    assert(frame_offset(0, budget, 0, budget, budget, 64) == 0);
    try {
        frame_offset(0, budget, 0, budget, budget + 1, 64);
        assert(false);
    } catch (const std::invalid_argument &error) {
        assert(std::string(error.what()).find("required 1048577 bytes, available 1048576 bytes") != std::string::npos);
    }
    assert(frame_offset(1024, 512, 1152, 384, 384, 64) == 128);
    rejects([] {
        frame_offset(1024, 512, 1152, 383, 384, 64);
    });
    rejects([] {
        frame_offset(1024, 512, 1152, 385, 384, 64);
    });
    rejects([] {
        frame_offset(1024, 512, 1025, 384, 384, 64);
    });
    check_hc();
    check_wo();
}
