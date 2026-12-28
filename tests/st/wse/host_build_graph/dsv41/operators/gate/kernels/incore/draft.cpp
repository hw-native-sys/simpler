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
#include "tensor.h"
#include "intrinsic.h"
#include <wse/collective.h>
#include <wse/pipe_sync.h>
#include "../../../../common/linx_core_context.h"
#include "../orchestration/draft.h"
#include "gate_math.h"
#include "select_topk.h"

namespace dsv41::draft_moe {
static_assert(sizeof(gate_math::RadixScratch) == sizeof(GateWorkspace::radix));

void map_rows(Dispatch &map, const Selection *selected, int local, unsigned requests) {
    map.count = requests;
    for (unsigned token = 0; token < Tokens; ++token) {
        map.rows[token] = -1;
        if (token >= Valid) continue;
        for (auto id : selected[token].ids)
            if (id == local) {
                map.rows[token] = map.count++;
                break;
            }
    }
}

// One PE owns five groups of eight MX32 vectors, including the corresponding scale bytes.
void pack(
    unsigned pe, const Dispatch &map, unsigned requests, bool routed, uint8_t *packed, uint8_t *external, __bf16 *shards
) {
    using namespace pto;
    constexpr auto groups = gate_math::QuantGroups;
    constexpr unsigned lanes = 32;
    using Data = global_tensor<uint8_t, RowMajor<groups, lanes>>;
    using Scale = global_tensor<uint8_t, RowMajor<1, groups>>;
    auto *scales = packed + Tokens * 5120;
    const unsigned rows = routed ? map.count : Valid;
    // The external request precedes local rows. Each PE also owns the tail of each panel.
    VecTileM16<uint8_t, groups, lanes> codes;
    VecTileM16<uint8_t, 1, groups> factors;
    for (unsigned g = pe * 40; g < (pe + 1) * 40; g += groups) {
        if (routed && requests) {
            Data src(external + g * lanes), dst(packed + g * lanes);
            Scale src_scale(external + 5120 + g), dst_scale(scales + g);
            TLOAD(codes, src);
            TLOAD(factors, src_scale);
            TSTORE(dst, codes);
            TSTORE(dst_scale, factors);
        }
        TEXPANDS(codes, uint8_t{0});
        TEXPANDS(factors, uint8_t{0});
        for (unsigned row = rows; row < Tokens; ++row) {
            Data dst(packed + row * 5120 + g * lanes);
            Scale dst_scale(scales + row * 160 + g);
            TSTORE(dst, codes);
            TSTORE(dst_scale, factors);
        }
    }
    // AllGather gives [rank,token,64]. Read four H64 slices directly as eight MX32 groups.
    static constexpr auto offsets = [] {
        std::array<uint32_t, groups * lanes> indices{};
        for (unsigned i = 0; i < indices.size(); ++i)
            indices[i] = ((i / 64) * Tokens * 64 + i % 64) * sizeof(__bf16);
        return indices;
    }();
    CubeTileM16<uint32_t, groups, lanes> index;
    global_tensor<const uint32_t, RowMajor<groups, lanes>> relative(offsets.data());
    TLOAD(index, relative);
    for (unsigned token = 0; token < Valid; ++token) {
        const int row = routed ? map.rows[token] : static_cast<int>(token);
        if (row < 0) continue;
        for (unsigned g = pe * 40; g < (pe + 1) * 40; g += groups) {
            global_tensor<__bf16, RowMajor<4 * Tokens, 64>> src(shards + (g / 2 * Tokens + token) * 64);
            VecTileM16<__bf16, groups, lanes> input;
            MGATHER(input, src, index);
            auto *q = packed + 5120 * row + lanes * g;
            auto *s = scales + 160 * row + g;
            if (routed) gate_math::quantize_tile<true>(input, q, s);
            else gate_math::quantize_tile(input, q, s);
        }
    }
}
}  // namespace dsv41::draft_moe

extern "C" void kernel_entry(int64_t *args) {
    using namespace dsv41::draft_moe;
    auto data = [&](unsigned n) {
        const auto &view = *reinterpret_cast<const Tensor *>(args[n]);
        return reinterpret_cast<uint8_t *>(view.buffer.addr + view.start_offset);
    };
    auto &w = *reinterpret_cast<GateWorkspace *>(data(7));
    const auto &table = w.table;
    const unsigned rank = table.group.rank(), pe = get_pe_id();
    const unsigned local = args[8], requests = args[9];
    operator_linx::invoke(args, [&] {
        auto block = wse::init_block_group(args);
        gate_math::gate_partial<Experts>(
            rank, pe, reinterpret_cast<__bf16 *>(data(0)), reinterpret_cast<__bf16 *>(data(1)), w.partial
        );
        pipe_sync();
        block.sync();
        if (!pe) {
            wse::allreduce<float>(args, table.group, table.sum, LogitBytes, wse::ReduceOp::SUM);
            wse::allgather(args, table.group, table.x, XBytes);
        }
        block.sync();
        if (rank < Valid)
            gate_math::select_radix<Experts, TopK>(
                w.logits + rank * Experts, reinterpret_cast<float *>(data(2)), w.choice.ids, w.choice.weights,
                *reinterpret_cast<gate_math::RadixScratch *>(w.radix), pe
            );
        else if (rank < Tokens && !pe) w.choice = {{-1, -1, -1}, {}};
        pipe_sync();
        block.sync();
        auto &map = *reinterpret_cast<Dispatch *>(data(5));
        if (!pe) {
            wse::allgatherv(args, table.group, table.selection, Selections);
            map_rows(map, reinterpret_cast<const Selection *>(data(4)), local, requests);
        }
        block.sync();
        if (rank < UpRanks)
            pack(pe, map, requests, rank < LocalUp, data(6), data(3), reinterpret_cast<__bf16 *>(w.x_shards));
        else {
            pto::VecTileM16<uint8_t, 1, 16> empty;
            pto::global_tensor<uint8_t, pto::RowMajor<1, 16>> dst(data(6) + 16 * pe);
            pto::TEXPANDS(empty, uint8_t{0});
            pto::TSTORE(dst, empty);
        }
        pipe_sync();
    });
}
