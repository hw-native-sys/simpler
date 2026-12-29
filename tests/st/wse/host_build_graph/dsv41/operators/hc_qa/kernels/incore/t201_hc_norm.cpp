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

#include <pto/pto-inst.hpp>

namespace hc_qa_math {

using namespace pto;

template <unsigned K, unsigned InputStride>
inline void coefficient_tile(__bf16 *input, __bf16 *weights, float *statistics, unsigned pe) {
    using Product = CubeAccumulatorM32<float, 32, 16, 8, 16>;
    using Half = CubeAccumulatorM32<float, 32, 8, 8, 8>;
    using Panel = VecTileM32<float, 32, 8, 8, 8>;
    using Index = CubeTileM32<uint32_t, 32, 8, 8, 8>;

    CubeTileM32<__bf16, 8, K> x;
    global_tensor<__bf16, RowMajor<8, InputStride>> input_rows(input);
    TLOAD(x, input_rows);
    for (unsigned n = 0; n < 24; n += 8) {
        CubeTileN8<__bf16, K, 16> w;
        global_tensor<__bf16, RowMajor<K, 48>> weight_panel(weights + 2 * n);
        TLOAD(w, weight_panel);
        Product acc;
        TMATMUL(acc, x, w);

        // Each N16 panel contains eight high columns followed by their residuals.
        TileReader<Product> halves(acc);
        auto high_columns = halves.read<Half>(0);
        auto low_columns = halves.read<Half>(Half::LogicalTileBytes / 128);
        Panel high, low, local, stream0, stream1, stream2, stream3;
        TCVT(high, high_columns);
        TCVT(low, low_columns);
        TADD(local, high, low);
        // Each PE publishes its partial to a separate shared Tile.
        SharedTile<Panel> partial0, partial1, partial2, partial3;
        TMOV<8>(partial0, local);
        TMOV<4>(partial1, local);
        TMOV<2>(partial2, local);
        TMOV<1>(partial3, local);
        TMOV(stream0, partial0);
        TMOV(stream1, partial1);
        TMOV(stream2, partial2);
        TMOV(stream3, partial3);
        Panel zero, sum0, sum1, sum2, total;
        TEXPANDS(zero, 0.f);
        TADD(sum0, zero, stream0);
        TADD(sum1, sum0, stream1);
        TADD(sum2, sum1, stream2);
        TADD(total, sum2, stream3);

        // Publish the same two rows this PE reduces in the statistics collective.
        Index row, col, row_offset, element, bytes, row_owner;
        PredicateTile<Index> mask;
        dsv41::indices::row_indices(row);
        TCI(col, uint32_t{0});
        TMULS(row_offset, row, 32u);
        TADD(element, row_offset, col);
        TMULS(bytes, element, uint32_t(sizeof(float)));
        TSHRS(row_owner, row, 1);
        TCMPS<CmpMode::EQ>(mask, row_owner, pe);
        global_tensor<float, RowMajor<256, 1>> dest(statistics + n);
        MSCATTER_MASK(dest, total, bytes, mask);
    }
}
}  // namespace hc_qa_math

using hc_qa_math::mix_chunk;
using hc_qa_math::sqrt_value;

static void prepare_token(uint8_t *local, unsigned prefix, unsigned pe, unsigned t, BF *input, float *pre_mix) {
    const unsigned width = HiddenShard;
    BF *x = input + t * 4 * width;
    BF *y = at<BF>(local, (layout::Y - prefix)) + t * width;
    float *stat = at<float>(local, (layout::STATISTICS - prefix)) + t * 32;
    float *scratch = at<float>(local, (layout::SCRATCH - prefix)) + 32 * pe;
    float x2 = 0, y2 = 0;
    for (unsigned k = 0; k < width; k += 32)
        mix_chunk<32>(x + k, width, pre_mix + 4 * t, y + k, scratch, x2, y2);
    stat[24] = x2;
    stat[25] = y2;
    std::fill_n(stat + 26, 6, 0.0f);
}

static void apply_norm32(BF *y, BF *gamma, float inv, BF *out, F8 *codes, E8 *scale_byte, F8 *cube, E8 *cube_scale) {
    Vector<BF, 32> norm;
    hc_qa_math::normalize32(y, gamma, inv, out, norm);
    dsv41::Ocp32Codes packed;
    dsv41::Ocp32Scale scale;
    dsv41::quantize_ocp32(norm, packed, scale);
    dsv41::store_ocp32(packed, scale, codes, scale_byte);
    dsv41::store_ocp32(packed, scale, cube, cube_scale);
}

static void
normalize_quantize(uint8_t *local, unsigned prefix, uint8_t *model, unsigned pe, unsigned t, float rms_epsilon) {
    const auto *stat = at<float>(local, (layout::STATISTICS - prefix)) + 32 * t;
    const float inv =
        1.0f /
        sqrt_value(stat[25] * (1.0f / 5120) + rms_epsilon, at<float>(local, (layout::SCRATCH - prefix)) + 32 * pe);
    for (unsigned g = 0; g < HiddenShard / 32; ++g) {
        BF *y = at<BF>(local, (layout::Y - prefix)) + t * HiddenShard + 32 * g;
        apply_norm32(
            y, at<BF>(model, layout::GAMMA) + 32 * g, inv,
            at<BF>(local, (layout::NORM - prefix)) + HiddenShard * t + 32 * g,
            at<F8>(local, (layout::Q - prefix)) + HiddenShard * t + 32 * g,
            at<E8>(local, (layout::QSCALE - prefix)) + (HiddenShard / 32) * t + g,
            at<F8>(local, (layout::CUBE_A - prefix)) + PanelK * t + 32 * g,
            at<E8>(local, (layout::CUBE_AS - prefix)) + (PanelK / 32) * t + g
        );
    }
}

static void prepare_local(uint8_t *local, unsigned prefix, uint8_t *model, unsigned pe, BF *x, float *pre_mix) {
    for (unsigned t = pe * 2; t < pe * 2 + 2; ++t) {
        prepare_token(local, prefix, pe, t, x, pre_mix);
    }
    auto *weights = at<BF>(model, layout::FN) + pe * HiddenShard * 48;
    auto *input = x + pe * HiddenShard;
    hc_qa_math::coefficient_tile<HiddenShard, 4 * HiddenShard>(
        input, weights, at<float>(local, (layout::STATISTICS - prefix)), pe
    );
}

// Keep the original FP32 rank order. A tree sum can round across a downstream BF16 boundary.
static void sum_statistics(uint8_t *local, unsigned pe) {
    using Row = global_tensor<float, RowMajor<26, 1>>;
    using Values = VecTileM32<float, 32, 1, 26, 1>;
    for (unsigned t = 2 * pe; t < 2 * pe + 2; ++t) {
        auto *src = at<float>(local, layout::COMM_DST) + 32 * t;
        Row first(src);
        Values total;
        TLOAD(total, first);
        for (unsigned rank = 1; rank < FrontMembers; ++rank) {
            Row row(src + rank * (layout::STAT_PAYLOAD / sizeof(float)));
            Values input;
            TLOAD(input, row);
            TADD(total, total, input);
        }
        auto *dst = at<float>(local, layout::COMM_SRC) + 32 * t;
        Row result(dst);
        TSTORE(result, total);
        std::fill_n(dst + 26, 6, 0.0f);
    }
}

extern "C" void kernel_entry(int64_t *args) {
    auto *local = address(args[0]);
    const unsigned prefix = layout::PRIVATE_BYTES - args[9];
    const unsigned pe = get_pe_id(args);
    const auto rms_epsilon = __builtin_bit_cast(float, static_cast<uint32_t>(args[7]));
    auto group = wse::init_group(args, args[6]);
    auto block = wse::init_block_group(args);
    synchronize_inputs(group);
    // All ranks retire the previous launch before clearing arrivals and saved targets.
    peer::zero_bytes(local + (layout::COMM_NOTIFY - prefix), layout::COMM_NOTIFY_BYTES, pe);
    synchronize_inputs(group);
    if (args[8]) {
        const uint32_t remote_mask = *reinterpret_cast<const uint32_t *>(local + (layout::INPUT_MASK_OFF - prefix));
        const auto *plan = local + (layout::INPUT_PLAN_OFF - prefix);
        const auto &hdr = *reinterpret_cast<const wse::CollectiveGroup<FrontMembers> *>(plan);
        const auto send_count = *reinterpret_cast<const uint32_t *>(plan + sizeof(hdr));
        const auto &recv = *reinterpret_cast<const wse::AllToAllVReceive *>(plan + sizeof(hdr) + 4);
        const auto *sends = reinterpret_cast<const wse::AllToAllVSend *>(plan + sizeof(hdr) + 12);
        if (!pe && (send_count || recv.remote_bytes)) wse::alltoallv(args, hdr, sends, send_count, recv);
        for (unsigned field = 0; field < 2; ++field) {
            if (!((args[8] & ~remote_mask) & (1u << field))) continue;
            const auto &t = tensor(args[1 + field]);
            const auto *src_base =
                reinterpret_cast<const uint8_t *>(t.buffer.addr) + t.start_offset * get_element_size(t.dtype);
            auto *dst_base = local + ((field ? 4096u : 0u) - prefix);
            const unsigned bytes = field ? 128u : 4096u;
            const unsigned chunk = bytes / 4;
            if (field == 0) {
                for (unsigned off = 0; off < chunk; off += 128) {
                    Memory<uint8_t, 128> src(const_cast<uint8_t *>(src_base + pe * chunk + off));
                    Memory<uint8_t, 128> dst(dst_base + pe * chunk + off);
                    Vector<uint8_t, 128> v;
                    TLOAD(v, src);
                    TSTORE(dst, v);
                }
            } else if (pe == 0) {
                Memory<uint8_t, 128> src(const_cast<uint8_t *>(src_base));
                Memory<uint8_t, 128> dst(dst_base);
                Vector<uint8_t, 128> v;
                TLOAD(v, src);
                TSTORE(dst, v);
            }
        }
        pipe_sync();
        block.sync();
    }
    operator_linx::invoke(args, [&] {
        auto *x = (args[8] & 1) ? local : address(args[1]);
        auto *pre_mix = (args[8] & 2) ? local + (4096u - prefix) : address(args[2]);
        prepare_local(
            local, prefix, address(args[3]), pe, reinterpret_cast<BF *>(x), reinterpret_cast<float *>(pre_mix)
        );
        pipe_sync();
        block.sync();
        const auto &stat_table =
            *reinterpret_cast<const layout::Table<FrontMembers> *>(local + (layout::STAT_TABLE_OFF - prefix));
        if (pe == 0) wse::gather(args, stat_table.group, stat_table.buffers, layout::STAT_PAYLOAD);
        pipe_sync();
        block.sync();
        if (stat_table.group.rank() == 0) sum_statistics(local + args[9], pe);
        pipe_sync();
        block.sync();
        if (pe == 0) {
            const auto &bcast_table =
                *reinterpret_cast<const layout::Table<FrontMembers> *>(local + (layout::STAT_BCAST_TABLE_OFF - prefix));
            wse::broadcast(args, bcast_table.group, bcast_table.buffers, layout::STAT_PAYLOAD);
        }
        pipe_sync();
        block.sync();
        for (unsigned t = 2 * pe; t < 2 * pe + 2; ++t)
            normalize_quantize(local, prefix, address(args[3]), pe, t, rms_epsilon);
        pipe_sync();
    });
}
