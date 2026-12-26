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
#include "frame.h"
#include "../../../../common/collective_group.h"

static void project_qa_columns(uint8_t *local, unsigned pe) {
    // All ten output panels use the same eight K128 activation rows.
    static_assert(PanelK == 128);
    CubeTileM32<F8, 8, PanelK> input;
    CubeTileM32<E8, 8, PanelK / 32> input_scale;
    global_tensor<F8, RowMajor<8, PanelK>> input_rows(at<F8>(local, layout::CUBE_A));
    global_tensor<E8, RowMajor<8, PanelK / 32>> input_scales(at<E8>(local, layout::CUBE_AS));
    TLOAD(input, input_rows);
    TLOAD(input_scale, input_scales);

    for (unsigned panel = 0; panel < 10; ++panel) {
        const unsigned n = 320 * pe + 32 * panel;
        // The last panel of each PE is exposed alongside the activation rows.
        const auto offset =
            panel == 9 ? layout::CUBE_A + 8 * PanelK + pe * PanelK * 32 : layout::WQA + (9 * pe + panel) * PanelK * 32;
        auto *operand = at<uint8_t>(local, offset);
        CubeTileN8<F8, PanelK, 32> weight;
        CubeTileM32<E8, 32, PanelK / 32> weight_scale;
        global_tensor<F8, RowMajor<PanelK, 32>> weight_panel(reinterpret_cast<F8 *>(operand));
        global_tensor<E8, RowMajor<32, PanelK / 32>> weight_scales(at<E8>(local, layout::WSCALE) + n * (PanelK / 32));
        TLOAD(weight, weight_panel);
        TLOAD(weight_scale, weight_scales);
        dsv41::Acc result;
        TMATMUL_MX(result, input, input_scale, weight, weight_scale);
        global_tensor<float, RowMajor<8, 1280>> output(at<float>(local, layout::PACKED) + n);
        TSTORE(output, result);
    }
}

static void write_coefficients(uint8_t *local, unsigned pe) {
    const unsigned first = 2 * pe;
    hc_qa_math::finish_coefficients(
        at<float>(local, layout::STATISTICS) + 32 * first, at<float>(local, layout::SCALES),
        at<float>(local, layout::BASE), at<float>(local, layout::COEFFICIENTS) + 24 * first
    );
}

static void finalize(uint8_t *local, unsigned pe) {
    const unsigned pitch = 1280;
    for (unsigned t = 2 * pe; t < 2 * pe + 2; ++t) {
        const auto *src_d = at<double>(local, layout::COMM_DST) + t * pitch;
        auto *q = at<float>(local, layout::PACKED) + t * pitch;
        for (unsigned n = 0; n < 1280; ++n)
            q[n] = static_cast<float>(src_d[n]);
        pipe_sync();
        for (unsigned n = 0; n < 1280; n += 32) {
            Memory<float, 32> ms(q + n);
            Memory<BF, 32> md(at<BF>(local, layout::QA) + t * 1280 + n);
            Vector<float, 32> src;
            Vector<BF, 32> dest;
            TLOAD(src, ms);
            TCVT(dest, src);
            TSTORE(md, dest);
        }
    }
    write_coefficients(local, pe);
}

extern "C" void kernel_entry(int64_t *args) {
    auto *local = address(args[0]);
    const auto *table = address(args[1]);
    const unsigned pe = get_pe_id(args);
    auto group = wse::init_group(args, args[4]);
    auto block = wse::init_block_group(args);
    synchronize_inputs(group);
    operator_linx::invoke(args, [&] {
        project_qa_columns(local, pe);
        pipe_sync();
        block.sync();
        for (unsigned t = 2 * pe; t < 2 * pe + 2; ++t) {
            const auto *src = at<float>(local, layout::PACKED) + t * 1280u;
            auto *dst = at<double>(local, layout::COMM_SRC) + t * 1280u;
            for (unsigned n = 0; n < 1280u; ++n)
                dst[n] = static_cast<double>(src[n]);
        }
        pipe_sync();
        block.sync();
        if (pe == 0) {
            const auto &ranks = *reinterpret_cast<const std::array<uint32_t, FrontMembers> *>(table);
            const auto &buffers = *reinterpret_cast<const std::array<wse::CollectiveBuffer, FrontMembers> *>(
                table + layout::PACKED_TABLE
            );
            wse::allreduce<double>(args, dsv41::collective_group(group, ranks), buffers, 81920u, wse::ReduceOp::SUM);
        }
        pipe_sync();
        block.sync();
        finalize(local, pe);
        pipe_sync();
    });
}
