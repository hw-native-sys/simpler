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
#include "wse/collective_requirements.h"

static_assert(wse::broadcast_requirements(8, 0, 16).counter_count == 0);
static_assert(wse::broadcast_requirements(8, 7, 16).counter_count == 1);
static_assert(wse::scatter_requirements(6, 4, 16).scratch_bytes == 32);
static_assert(wse::gather_requirements(8, 4, 16).scratch_bytes == 64);
static_assert(wse::gather_requirements(8, 0, 16).counter_count == 3);
static_assert(wse::reduce_requirements<double>(8, 0, 16).scratch_bytes == 64);
static_assert(wse::allgather_requirements(12, 0, 16).counter_count == 4);
static_assert(wse::allgather_requirements(12, 1, 16).counter_count == 1);
static_assert(wse::reduce_scatter_requirements(8, 0, 16).scratch_bytes == 15 * 16);
static_assert(wse::reduce_scatter_requirements(12, 1, 16).scratch_bytes == 0);
static_assert(wse::alltoall_requirements(1, 0, 16).counter_count == 0);
static_assert(wse::alltoall_requirements(8, 0, 16).counter_count == 1);

constexpr wse::DmaLayout<2> row = {{{0, 0, 4}, {0, 4, 0}}};
constexpr std::array<wse::DmaLayout<2>, 2> blocks = {row, row};
static_assert(wse::allgatherv_requirements(0, row).counter_count == 0);
static_assert(wse::allgatherv_requirements(1, row).counter_count == 1);
static_assert(wse::alltoallv_requirements(0, blocks).counter_count == 1);
static_assert(wse::alltoallv_requirements(1, blocks).counter_count == 0);

static_assert(wse::allreduce_requirements(1, 0, 4).scratch_bytes == 0);
static_assert(wse::allreduce_requirements(8, 0, 128 * 1024).scratch_bytes == 112 * 1024);
static_assert(wse::allreduce_requirements(8, 0, 12).scratch_bytes == 16);
static_assert(wse::allreduce_requirements<double>(80, 0, 512).alignment == 8);
static_assert(wse::allreduce_requirements<double>(80, 15, 512).scratch_bytes == 1016);
static_assert(wse::allreduce_requirements<double>(80, 15, 512).counter_count == 13);
static_assert(wse::allreduce_requirements<double>(80, 16, 512).scratch_bytes == 504);
static_assert(wse::allreduce_requirements<double>(80, 63, 512).counter_count == 12);
static_assert(wse::allreduce_requirements<double>(80, 64, 512).scratch_bytes == 0);
static_assert(wse::allreduce_requirements<double>(80, 79, 512).counter_count == 1);

int main() {
    for (auto req : {std::array<unsigned, 3>{0, 0, 4}, {8, 8, 4}, {8, 0, 0}, {8, 0, 5}}) {
        try {
            wse::allreduce_requirements<float>(req[0], req[1], req[2]);
            return 1;
        } catch (const std::invalid_argument &) {}
    }
    try {
        wse::allreduce_requirements<float>(3, 0, UINT32_MAX - 3);
        return 1;
    } catch (const std::overflow_error &) {
        return 0;
    }
}
