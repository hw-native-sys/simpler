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
#include "../../../../kernels/incore/kernel.h"
#include "kernel.h"
#include <wse/collective.h>
#include "../orchestration/layout.h"

namespace dsv41::draft {
using expert120::BF;
using expert120::E8;
using expert120::F4;
using expert120::F8;

template <unsigned Width>
void project_up(unsigned rank, unsigned pe, const Dispatch &map, uint8_t *packed, uint8_t *weights, uint8_t *panel) {
    const bool routed = rank < LocalUp;
    constexpr unsigned width = Width;
    const unsigned codes = width * (routed ? 2560 : 5120), stride = codes + width * 160;
    const uint64_t rows = routed ? map.count : Valid;
    if (!rows) {
        pto::VecTileM16<uint8_t, 2, Width> zero;
        pto::VecTileM16<uint8_t, 2, Width / 32> scale;
        pto::global_tensor<uint8_t, pto::RowMajor<2, Width>> q(panel + 2 * pe * Width);
        pto::global_tensor<uint8_t, pto::RowMajor<2, Width / 32>> s(panel + Tokens * Width + 2 * pe * (Width / 32));
        pto::TEXPANDS(zero, uint8_t{0});
        pto::TEXPANDS(scale, uint8_t{0});
        pto::TSTORE(q, zero);
        pto::TSTORE(s, scale);
        return;
    }
    up::project_activate_quantize<false>(
        reinterpret_cast<F8 *>(packed), reinterpret_cast<E8 *>(packed + Tokens * 5120), weights,
        reinterpret_cast<E8 *>(weights + codes), weights + stride, reinterpret_cast<E8 *>(weights + stride + codes),
        reinterpret_cast<F8 *>(panel), reinterpret_cast<E8 *>(panel + Tokens * width), pe, routed ? 1 : 4, &rows
    );
}

template <unsigned Width>
void unpack(unsigned pe, unsigned rows, uint8_t *panels, uint8_t *hidden) {
    constexpr unsigned scales = Width / 32;
    constexpr unsigned stride = Tokens * (Width + scales);
    using namespace pto;
    // AllGatherV concatenates per-rank panels. One PE owns two complete hidden rows.
    for (unsigned row = pe; row < Tokens; row += 4) {
        VecTileM16<uint8_t, 4, Width> codes;
        VecTileM16<uint8_t, 12, scales> factors;
        if (row >= rows) {
            TEXPANDS(codes, uint8_t{0});
            TEXPANDS(factors, uint8_t{0});
        }
        for (unsigned lane = 0; lane < 2304 / Width; lane += 4) {
            if (row < rows) {
                global_tensor<uint8_t, RowMajor<4, stride>> src(panels + lane * stride + row * Width);
                TLOAD(codes, src);
            }
            global_tensor<uint8_t, RowMajor<4, Width>> dst(hidden + row * 2304 + lane * Width);
            TSTORE(dst, codes);
        }
        for (unsigned lane = 0; lane < 2304 / Width; lane += 12) {
            if (row < rows) {
                global_tensor<uint8_t, RowMajor<12, stride>> src(
                    panels + lane * stride + Tokens * Width + row * scales
                );
                TLOAD(factors, src);
            }
            global_tensor<uint8_t, RowMajor<12, scales>> dst(hidden + Tokens * 2304 + row * 72 + lane * scales);
            TSTORE(dst, factors);
        }
    }
}

template <class W>
void project_down(unsigned pe, uint64_t rows, uint8_t *hidden, uint8_t *weights, BF *dst) {
    constexpr unsigned codes = 2304 * 64 / (std::is_same_v<W, F4> ? 2 : 1);
    down::Expert expert{};
    expert.count = &rows;
    expert.q = reinterpret_cast<F8 *>(hidden);
    expert.s = reinterpret_cast<E8 *>(hidden + Tokens * 2304);
    expert.w = weights;
    expert.ws = reinterpret_cast<E8 *>(weights + codes);
    expert.local = dst;
    down::project<W, 64>(expert, pe, Tokens);
}
}  // namespace dsv41::draft

extern "C" void kernel_entry(int64_t *args) {
    using namespace dsv41::draft;
    auto data = [&](unsigned n) {
        const auto &view = *reinterpret_cast<const Tensor *>(args[n]);
        return reinterpret_cast<uint8_t *>(view.buffer.addr + view.start_offset);
    };
    auto &w = *reinterpret_cast<FfnWorkspace *>(data(6));
    const auto &table = w.table;
    const auto &map = *reinterpret_cast<const Dispatch *>(data(0));
    const unsigned rank = table.group.rank(), pe = get_pe_id();
    operator_linx::invoke(args, [&] {
        auto block = wse::init_block_group(args);
        if (rank < LocalUp) project_up<96>(rank, pe, map, data(1), data(2), w.panel);
        else if (rank < UpRanks) project_up<64>(rank, pe, map, data(1), data(2), w.panel);
        pipe_sync();
        block.sync();
        if (!pe) wse::allgatherv(args, table.group, table.hidden, Hidden);
        block.sync();
        auto *local = data(4);
        auto *shared = local + HiddenBytes;
        unpack<96>(pe, map.count, w.panels, local);
        unpack<64>(pe, Valid, w.panels + HiddenBytes, shared);
        auto *down = data(5);
        if (!map.count) {
            pto::VecTileM16<BF, 2, 64> zero;
            pto::global_tensor<BF, pto::RowMajor<2, 64>> dst(reinterpret_cast<BF *>(down) + 2 * pe * 64);
            pto::TEXPANDS(zero, static_cast<BF>(0.f));
            pto::TSTORE(dst, zero);
        }
        pipe_sync();
        block.sync();
        auto *weights = data(3);
        project_down<F4>(pe, map.count, local, weights, reinterpret_cast<BF *>(down));
        project_down<F8>(pe, Valid, shared, weights + 64 * (1152 + 72), reinterpret_cast<BF *>(down + XBytes));
        pipe_sync();
    });
}
