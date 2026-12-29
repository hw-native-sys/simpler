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
#include <pto/pto-inst.hpp>
#include <limits>
#include <wse/collective.h>
#include "tensor.h"
#include "intrinsic.h"
#include "../../../../common/linx_core_context.h"
#include "../orchestration/layout.h"

namespace dsv41::sampling {
template <class T>
static T *address(int64_t arg) {
    const auto &t = *reinterpret_cast<const Tensor *>(arg);
    return reinterpret_cast<T *>(t.buffer.addr + t.start_offset);
}

constexpr auto Invalid = std::numeric_limits<int32_t>::max();
constexpr auto Infinity = std::numeric_limits<float>::infinity();

// The valid-row count covers both the reduction and the compare masks.
// An invalid score takes precedence over every finite winner, even in a losing tile.
template <unsigned Count>
static void consider(__bf16 *scores, unsigned first_id, float *scratch, Winner &best) {
    using namespace pto;
    VecTileM32<__bf16, 32, 1, Count, 1> rounded;
    VecTileM32<float, 32, 1, Count, 1> values, magnitude;
    VecTileM32<float, 32, 1, 1, 1> peak;
    global_tensor<__bf16, RowMajor<32, 1>> source(scores);
    global_tensor<float, RowMajor<32, 1>> output(scratch);
    TLOAD(rounded, source);
    TCVT(values, rounded);
    TABS(magnitude, values);
    if (TCMPS<CmpMode::LT>(magnitude, Infinity) != (uint64_t{1} << Count) - 1) {
        best = {Infinity, Invalid};
        return;
    }
    TCOLMAX(peak, values);
    TSTORE(output, peak);
    const float score = *reinterpret_cast<volatile float *>(scratch);
    if (score <= best.score) return;
    const auto mask = TCMPS<CmpMode::EQ>(values, score);
    best = {score, static_cast<int32_t>(first_id + __builtin_ctzll(mask))};
}

static void select(int64_t *args) {
    auto &work = *address<Workspace>(args[1]);
    const auto &tables = work.tables;
    const auto rank = tables.group.rank();
    const unsigned pe = get_pe_id();
    auto *scores = address<__bf16>(args[0]);
    auto *candidates = rank ? address<int32_t>(args[2]) : work.candidates;
    const auto base = vocab::boundary(rank), width = vocab::boundary(rank + 1) - base;
    const auto columns = width / PeCount, start = pe * columns;
    for (unsigned row = 0; row < Rows; ++row) {
        Winner best{-Infinity, Invalid};
        auto *input = scores + row * width + start;
        for (unsigned col = 0; col < 256; col += 32)
            consider<32>(input + col, base + start + col, work.peaks[pe], best);
        if (columns == 268) consider<12>(input + 256, base + start + 256, work.peaks[pe], best);
        else consider<16>(input + 256, base + start + 256, work.peaks[pe], best);
        work.lanes[pe][row] = best;
    }
    auto block = wse::init_block_group(args);
    block.sync();
    if (pe == 0) {
        for (unsigned row = 0; row < Rows; ++row) {
            // Contiguous ranges in PE order make the first maximum the smallest ID.
            auto best = work.lanes[0][row];
            for (unsigned lane = 1; lane < PeCount; ++lane) {
                const auto other = work.lanes[lane][row];
                if (other.score > best.score) best = other;
            }
            work.local[row] = best.score;
            candidates[row] = best.id;
        }
        wse::allreduce<float>(args, tables.group, tables.scores, sizeof(work.local), wse::ReduceOp::MAX);
        for (unsigned row = 0; row < Rows; ++row)
            if (work.maximum[row] != work.local[row]) candidates[row] = Invalid;
        wse::reduce<int32_t>(args, tables.group, tables.ids, sizeof(work.candidates), wse::ReduceOp::MIN);
        if (rank == 0) {
            auto &out = *address<Result>(args[2]);
            out.status = 1;
            for (const auto id : out.predictions)
                if (id == Invalid) out.status = -1;
        }
    }
    block.sync();
}
}  // namespace dsv41::sampling

extern "C" void kernel_entry(int64_t *args) {
    operator_linx::invoke(args, [&] {
        dsv41::sampling::select(args);
    });
}
