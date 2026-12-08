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
#include <cstdint>
namespace gate {
inline constexpr uint64_t X = 0;
inline constexpr uint64_t Weight = 1024;
inline constexpr uint64_t Bias = 50176;
inline constexpr uint64_t Scores = 51712;
inline constexpr uint64_t Selection = 64000;
inline constexpr uint64_t Scratch = 64128;
inline constexpr uint64_t Meta = 64256;
inline constexpr uint64_t Requests = 64384;
inline constexpr uint64_t ExternalQ = 64512;
inline constexpr uint64_t ExternalS = 146432;
inline constexpr uint64_t FullX = 148992;
inline constexpr uint64_t Table = 230912;
inline constexpr uint64_t Count = 231296;
inline constexpr uint64_t Map = 231424;
inline constexpr uint64_t Pair = 231552;
inline constexpr uint64_t RoutedQ = 231680;
inline constexpr uint64_t RoutedS = 313600;
inline constexpr uint64_t InputQ = 316160;
inline constexpr uint64_t InputS = 398080;
inline constexpr uint64_t DmaStage = 400640;
inline constexpr uint64_t ArenaBytes = 441600, ExchangeBytes = 2 * 80 * 8 * 384 * 4, Capacity = 16;
inline constexpr unsigned Roots[4] = {0, 30, 60, 90};
struct Endpoint {
    unsigned device, core;
};
inline constexpr Endpoint Placement[120] = {
    {0, 0},  {1, 1},  {2, 1},  {3, 1},  {0, 1},  {1, 2},  {2, 2},  {3, 2},  {0, 2},  {1, 3},  {2, 3},  {3, 3},
    {0, 3},  {1, 4},  {2, 4},  {3, 4},  {0, 4},  {1, 5},  {2, 5},  {3, 5},  {0, 5},  {1, 6},  {2, 6},  {3, 6},
    {0, 6},  {1, 7},  {2, 7},  {3, 7},  {0, 7},  {3, 8},  {1, 0},  {2, 8},  {3, 9},  {0, 8},  {1, 8},  {2, 9},
    {3, 10}, {0, 9},  {1, 9},  {2, 10}, {3, 11}, {0, 10}, {1, 10}, {2, 11}, {3, 12}, {0, 11}, {1, 11}, {2, 12},
    {3, 13}, {0, 12}, {1, 12}, {2, 13}, {3, 14}, {0, 13}, {1, 13}, {2, 14}, {3, 15}, {0, 14}, {1, 14}, {2, 15},
    {2, 0},  {3, 16}, {0, 15}, {1, 15}, {2, 16}, {3, 17}, {0, 16}, {1, 16}, {2, 17}, {3, 18}, {0, 17}, {1, 17},
    {2, 18}, {3, 19}, {0, 18}, {1, 18}, {2, 19}, {3, 20}, {0, 19}, {1, 19}, {2, 20}, {3, 21}, {0, 20}, {1, 20},
    {2, 21}, {3, 22}, {0, 21}, {1, 21}, {2, 22}, {1, 22}, {3, 0},  {0, 22}, {1, 23}, {2, 23}, {3, 23}, {0, 23},
    {1, 24}, {2, 24}, {3, 24}, {0, 24}, {1, 25}, {2, 25}, {3, 25}, {0, 25}, {1, 26}, {2, 26}, {3, 26}, {0, 26},
    {1, 27}, {2, 27}, {3, 27}, {0, 27}, {1, 28}, {2, 28}, {3, 28}, {0, 28}, {1, 29}, {2, 29}, {3, 29}, {0, 29}};
}  // namespace gate
