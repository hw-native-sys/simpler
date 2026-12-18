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
#pragma once
#include <initializer_list>
#include <array>
#include <cstdint>
#include <vector>

namespace dsv41::ffn {
constexpr unsigned Compute = 244, Directory = 219;
constexpr unsigned InvalidLane = 127;
struct Layout {
    uint64_t hq, hs;
    struct Down {
        uint64_t q, s, local, output, packed;
    } down[4];
    uint64_t tables[8], bytes;
    explicit Layout(unsigned cap) {
        uint64_t cursor = 512;
        auto reserve = [&](uint64_t bytes) {
            cursor = (cursor + 511) / 512 * 512;
            auto result = cursor;
            cursor += bytes;
            return result;
        };
        hq = reserve(cap * 96);
        hs = reserve(cap * 3);
        for (unsigned slot = 0; slot < 4; ++slot) {
            auto &d = down[slot];
            const unsigned width = slot == 3 ? 128 : 64;
            d.q = reserve(cap * 2304);
            d.s = reserve(cap * 72);
            d.local = reserve(cap * width * 2);
            d.output = reserve(cap * 5120 * 2);
            d.packed = reserve(8 * width * 2);
        }
        for (auto &table : tables)
            table = reserve(120 * 40);
        bytes = (cursor + 511) / 512 * 512;
    }
};
inline std::vector<unsigned> up_members(unsigned slot) {
    std::vector<unsigned> result;
    if (slot < 3) {
        for (unsigned rank = 30 * slot; rank < 30 * slot + 24; ++rank)
            result.push_back(rank);
    } else {
        for (unsigned rank = 90; rank < 120; ++rank)
            result.push_back(rank);
        for (unsigned group = 0; group < 3; ++group)
            for (unsigned lane : {24u, 25u})
                result.push_back(30 * group + lane);
    }
    return result;
}
inline std::vector<unsigned> down_members(unsigned slot) {
    const unsigned root = slot == 3 ? 90 : 30 * slot, first = slot == 3 ? 80 : 0, end = slot == 3 ? 120 : 80;
    std::vector<unsigned> result{root};
    for (unsigned rank = first; rank < end; ++rank)
        if (rank != root) result.push_back(rank);
    return result;
}
inline std::vector<unsigned> hidden_members(unsigned slot) {
    auto result = up_members(slot);
    for (unsigned rank : down_members(slot)) {
        bool present = false;
        for (unsigned source : result)
            present |= rank == source;
        if (!present) result.push_back(rank);
    }
    return result;
}
inline unsigned lane_of(const std::vector<unsigned> &members, unsigned rank) {
    for (unsigned lane = 0; lane < members.size(); ++lane)
        if (members[lane] == rank) return lane;
    return InvalidLane;
}
}  // namespace dsv41::ffn
