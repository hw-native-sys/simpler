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
#include "common/communication/indexer_exchange.h"
#include "operators/ffn/kernels/orchestration/layout.h"
#include "operators/hc_ffn/kernels/orchestration/orchestration.h"
#include "operators/indexer_qw/kernels/orchestration/orchestration.h"
#include "operators/sparse_attn/kernels/orchestration/layout.h"
#include <cassert>
#include <vector>

namespace hc = dsv41::hc_ffn;
namespace wo = dsv41::wo_input;
using wo::frame_offset;
using wo::Placement;
using wo::prepare_tables;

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
    for (unsigned i = 0; i < 80; ++i)
        members[i] = {0, 79 - i, 128 * (i + 1)};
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
        assert(group.member(i).core_id == 79 - i);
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
            assert(group.member(rank).core_id == 15 - peer);
            auto expected = l::buffer(128 * peer);
            assert(std::memcmp(table + sizeof(group) + rank * sizeof(expected), &expected, sizeof(expected)) == 0);
        }
    }
}

void check_query_owners() {
    using namespace dsv41::indexer_qw;
    // L2 and L24 assign the two spare projection columns to local owners 8 and 17.
    constexpr unsigned columns[] = {0, 3, 6, 9, 12, 15, 18, 8, 1, 4, 7, 10, 13, 16, 19, 17};
    IndexInputs index{};
    for (unsigned r = 0; r < 64; ++r)
        index.query_cores[r] = 30 * (r % 4) + columns[r / 4];
    for (bool rescan : {false, true}) {
        const unsigned start = rescan ? 8 : 1;
        configure(index, rescan, start, rescan);
        assert(index.count == (rescan ? 16u : 8u));
        // Two same-size rows remain in the same Reticle after the swap.
        std::swap(index.query_cores[0], index.query_cores[4]);
        rejects([&] {
            configure(index, rescan, start, rescan);
        });
        std::swap(index.query_cores[0], index.query_cores[4]);
    }
}

void check_notifications() {
    using namespace dsv41::indexer_exchange;
    // Cores 119 and 0 share a receiver. The two sends from 119 use one 509-byte threshold.
    const std::vector<unsigned> cores{119, 0, 30};
    std::array<std::array<uint8_t, 576>, 3> storage{};
    std::vector<uint8_t *> plans;
    for (auto &frame : storage)
        plans.push_back(frame.data() + sizeof(PlanHeader));
    const std::vector<std::array<uint32_t, 5>> edges{{0, 7, 2, 1, 1}, {0, 3, 2, 5, 508}, {1, 5, 2, 519, 512}};
    const auto prepare = [&](unsigned capacity) {
        write_pair_plans(cores, plans, {64, 128, 256}, {512, 512, 512}, edges, {0, 0, capacity});
    };
    rejects([&] {
        prepare(15);
    });
    prepare(16);
    std::array<PairRecv, 2> receives;
    std::memcpy(receives.data(), plans[2], sizeof(receives));
    assert(receives[0].pair.member(0).core_id == 119 && receives[0].pair.member(1).core_id == 30);
    assert(receives[1].pair.member(0).core_id == 0 && receives[1].pair.member(1).core_id == 30);
    assert(receives[0].notify_offset == 256 && receives[0].bytes == 509);
    assert(receives[1].notify_offset == 264 && receives[1].bytes == 512);
    std::array<wse::AllToAllVSend, 2> sends;
    std::memcpy(sends.data(), plans[0] + sizeof(PairSend), sizeof(sends));
    assert(
        sends[0].notify_offset == 256 && sends[0].src_offset == 7 && sends[0].dst_offset == 1 && sends[0].bytes == 1
    );
    assert(
        sends[1].notify_offset == 256 && sends[1].src_offset == 3 && sends[1].dst_offset == 5 && sends[1].bytes == 508
    );
}

int main() {
    // 0x08000100 exceeds the former 27-bit notify field; Core and length must survive above it.
    constexpr auto ffn_word = dsv41::ffn::SenderWord::pack(0x08000100u, 90u, 48u);
    static_assert(ffn_word == 0x305a08000100ull);
    constexpr auto ffn_sent = dsv41::ffn::SenderWord::unpack(ffn_word);
    static_assert(ffn_sent.notify_offset == 0x08000100u && ffn_sent.dst_core == 90u && ffn_sent.bytes == 48u);
    constexpr auto attn_word = sparse_attn_layout::SenderWord::pack(0x08000100u, 90u, 48u);
    static_assert(attn_word == 0x305a08000100ull);
    constexpr auto attn_sent = sparse_attn_layout::SenderWord::unpack(attn_word);
    static_assert(attn_sent.notify_offset == 0x08000100u && attn_sent.dst_core == 90u && attn_sent.bytes == 48u);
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
    check_query_owners();
    check_notifications();
    check_hc();
    check_wo();
}
