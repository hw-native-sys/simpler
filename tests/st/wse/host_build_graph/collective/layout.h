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
#include <wse/collective.h>

template <size_t N>
constexpr auto place(unsigned index) {
    std::array<wse::CollectiveBuffer, N> buffers{};
    for (unsigned r = 0; r < N; ++r) {
        unsigned off = index * 4096 + r * 32;
        buffers[r] = {off, 256, off + 256, 256, off + 512, 2048, off + 2560, 6};
    }
    return buffers;
}
inline constexpr auto agv_blocks = [] {
    wse::DmaLayout<8> blocks{};
    for (unsigned s = 0; s < 8; ++s)
        blocks[s] = {0, 16 * s, 4 * (s % 5)};
    return blocks;
}();
inline constexpr auto aav_blocks = [] {
    std::array<wse::DmaLayout<8>, 8> blocks{};
    for (unsigned s = 0; s < 8; ++s)
        for (unsigned d = 0; d < 8; ++d)
            blocks[s][d] = {16 * d, 16 * s, 4 * ((s + d) % 5)};
    return blocks;
}();
inline constexpr auto broadcast = place<8>(0);
inline constexpr auto gather = place<8>(1);
inline constexpr auto scatter = place<8>(2);
inline constexpr auto ag = place<8>(3);
inline constexpr auto aa = place<8>(4);
inline constexpr auto agv = place<8>(5);
inline constexpr auto aav = place<8>(6);
inline constexpr auto reduce = place<8>(7);
inline constexpr auto rs = place<8>(8);
inline constexpr auto ar = place<8>(9);
inline constexpr auto tail = place<8>(10);
inline constexpr auto six = [] {
    auto buffers = place<6>(11);
    for (unsigned r = 0; r < buffers.size(); ++r) {
        const auto req = wse::allreduce_requirements<float>(6, r, 36);
        buffers[r].scratch_bytes = req.scratch_bytes;
        buffers[r].counter_count = req.counter_count;
    }
    return buffers;
}();
inline constexpr auto broadcast6 = place<6>(12);
inline constexpr auto gather6 = place<6>(13);
inline constexpr auto scatter6 = place<6>(14);
inline constexpr auto ag6 = place<6>(15);
inline constexpr auto reduce6 = place<6>(16);
inline constexpr auto rs6 = place<6>(17);
inline constexpr auto maximum = place<8>(18);
inline constexpr auto minimum = place<8>(19);
inline constexpr auto large = [] {
    constexpr unsigned n = 128 * 1024;
    std::array<wse::CollectiveBuffer, 8> buffers{};
    for (unsigned r = 0; r < 8; ++r) {
        unsigned base = 81920 + r * 32;
        const auto req = wse::allreduce_requirements<float>(8, r, n);
        buffers[r] = {base, n, base + n, n, base + 2 * n, req.scratch_bytes, base + 3 * n, req.counter_count};
    }
    return buffers;
}();
