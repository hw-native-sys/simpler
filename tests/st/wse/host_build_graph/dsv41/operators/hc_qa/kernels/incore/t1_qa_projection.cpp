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
#include "kernel.h"
#include <wse/collective.h>
#include "../../../../kernels/incore/kernel.h"

static void project_qa_columns(uint8_t *local, uint8_t *model, unsigned pe) {
    // All ten output panels use the same eight K128 activation rows.
    static_assert(PanelK == 128);
    CubeTileM32<F8, 8, PanelK> input;
    CubeTileM32<E8, 8, PanelK / 32> input_scale;
    global_tensor<F8, RowMajor<8, PanelK>> input_rows(at<F8>(local, layout::CUBE_A - layout::STATISTICS));
    global_tensor<E8, RowMajor<8, PanelK / 32>> input_scales(at<E8>(local, layout::CUBE_AS - layout::STATISTICS));
    TLOAD(input, input_rows);
    TLOAD(input_scale, input_scales);

    for (unsigned panel = 0; panel < 10; ++panel) {
        const unsigned n = 320 * pe + 32 * panel;
        const auto offset =
            panel == 9 ? layout::LAST_PANEL + pe * PanelK * 32 : layout::WQA + (9 * pe + panel) * PanelK * 32;
        auto *operand = at<uint8_t>(model, offset);
        CubeTileN8<F8, PanelK, 32> weight;
        CubeTileM32<E8, 32, PanelK / 32> weight_scale;
        global_tensor<F8, RowMajor<PanelK, 32>> weight_panel(reinterpret_cast<F8 *>(operand));
        global_tensor<E8, RowMajor<32, PanelK / 32>> weight_scales(at<E8>(model, layout::WSCALE) + n * (PanelK / 32));
        TLOAD(weight, weight_panel);
        TLOAD(weight_scale, weight_scales);
        dsv41::Acc result;
        TMATMUL_MX(result, input, input_scale, weight, weight_scale);
        global_tensor<float, RowMajor<8, 1280>> output(at<float>(local, layout::PACKED - layout::STATISTICS) + n);
        TSTORE(output, result);
    }
}

static void write_coefficients(uint8_t *local, uint8_t *model, unsigned pe) {
    const unsigned first = 2 * pe;
    hc_qa_math::finish_coefficients(
        at<float>(local, 0) + 32 * first, at<float>(model, layout::SCALES), at<float>(model, layout::BASE),
        at<float>(local, layout::COEFFICIENTS - layout::STATISTICS) + 24 * first
    );
}

static void finalize(uint8_t *local, unsigned pe) {
    const unsigned pitch = 1280;
    for (unsigned t = 2 * pe; t < 2 * pe + 2; ++t) {
        auto *q = at<float>(local, layout::PACKED - layout::STATISTICS) + t * pitch;
        for (unsigned n = 0; n < 1280; n += 32) {
            Memory<float, 32> ms(q + n);
            Memory<BF, 32> md(at<BF>(local, layout::QA - layout::STATISTICS) + t * 1280 + n);
            Vector<float, 32> src;
            Vector<BF, 32> dest;
            TLOAD(src, ms);
            TCVT(dest, src);
            TSTORE(md, dest);
        }
    }
}

// Each PE sums one quarter of a gathered chunk in logical K-shard order.
static void sum_qa_chunk(uint8_t *temp, unsigned pe) {
    constexpr unsigned width = layout::STAT_PAYLOAD / (4 * sizeof(float));
    auto *rows = at<float>(temp, layout::COMM_DST) + pe * width;
    Vector<float, width> total;
    Memory<float, width> first(rows);
    TLOAD(total, first);
    for (unsigned rank = 1; rank < FrontMembers; ++rank) {
        Memory<float, width> row(rows + rank * (layout::STAT_PAYLOAD / sizeof(float)));
        Vector<float, width> partial;
        TLOAD(partial, row);
        TADD(total, total, partial);
    }
    Memory<float, width> result(at<float>(temp, layout::COMM_SRC) + pe * width);
    TSTORE(result, total);
}

extern "C" void kernel_entry(int64_t *args) {
    auto *local = address(args[0]);
    auto *temp = local + args[5];
    const unsigned pe = get_pe_id(args);
    auto group = wse::init_group(args, args[4]);
    auto block = wse::init_block_group(args);
    synchronize_inputs(group);
    operator_linx::invoke(args, [&] {
        project_qa_columns(local, address(args[1]), pe);
        pipe_sync();
        block.sync();
        // K201 supplies 26 statistics per 32-float row. Once write_coefficients consumes
        // slots 0 through 24, QA staging uses all 1024 bytes including row padding.
        write_coefficients(local, address(args[1]), pe);
        pipe_sync();
        block.sync();
        const auto &gather = *reinterpret_cast<const layout::Table<FrontMembers> *>(
            local + (layout::STAT_TABLE_OFF - layout::STATISTICS)
        );
        const auto &bcast = *reinterpret_cast<const layout::Table<FrontMembers> *>(
            local + (layout::STAT_BCAST_TABLE_OFF - layout::STATISTICS)
        );
        constexpr uint32_t chunk = layout::STAT_PAYLOAD;
        constexpr uint32_t slice = chunk / 4;
        auto *staging = local + pe * slice;
        for (uint32_t offset = 0; offset < layout::QA_PAYLOAD; offset += chunk) {
            auto *packed = local + (layout::PACKED - layout::STATISTICS) + offset + pe * slice;
            peer::copy_bytes(staging, packed, slice);
            pipe_sync();
            block.sync();
            if (!pe) wse::gather(args, gather.group, gather.buffers, chunk);
            pipe_sync();
            block.sync();
            if (gather.group.rank() == 0) sum_qa_chunk(temp, pe);
            pipe_sync();
            block.sync();
            if (!pe) wse::broadcast(args, bcast.group, bcast.buffers, chunk);
            pipe_sync();
            block.sync();
            peer::copy_bytes(packed, staging, slice);
            pipe_sync();
            block.sync();
        }
        finalize(local, pe);
        pipe_sync();
    });
}
