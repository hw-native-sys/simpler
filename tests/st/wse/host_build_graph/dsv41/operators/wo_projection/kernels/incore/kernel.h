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
#include "../../../../kernels/incore/kernel.h"
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include <wse/collective.h>
#include "intrinsic.h"
#include <wse/group.h>
#include "../orchestration/layout.h"

namespace {
using namespace pto;
// Eight live rows in a 32-row M32 tile. Padded rows stay zero.
template <class T, int Cols, int ValidCols>
using M32 = Tile<Location::Vec, T, 32, Cols, BLayout::CubeM32, 8, ValidCols, SLayout::NoneBox, 512, PadValue::Zero>;
// A one-column M32 cell. Elementwise ops require Cols to match that cell.
template <class T>
using Col32 = Tile<Location::Vec, T, 32, 1, BLayout::CubeM32, 8, 1, SLayout::NoneBox, 512, PadValue::Zero>;
using Rounded = M32<__bf16, 32, 32>;
using Clipped = M32<float, 32, 32>;

// OCP MX32 quantization, one group per live row. RowMax needs a 32-column
// carrier, which one TCVT narrows to the single-column cell that the exponent
// arithmetic and the reciprocal broadcast both require. The clipped values and
// the scale field 2^(scale-127) stay in tiles for the K128 gather.
__attribute__((always_inline)) static void quantize_tile(Rounded &rounded, Clipped &clipped, Col32<float> &code) {
    M32<float, 32, 32> activation, scaled, low;
    M32<__bf16, 32, 32> absolute;
    M32<__bf16, 32, 1> peak_wide;
    Col32<float> peak;
    Col32<uint32_t> exponent, scale, reciprocal, special;
    PredicateTile<Col32<uint32_t>> mask;
    auto magnitude = reinterpret_tile<uint32_t>(peak);
    TABS(absolute, rounded);
    TROWMAX(peak_wide, absolute);
    TCVT(peak, peak_wide);
    // scale = max(exponent - 8, 0), carried in place as an FP32 exponent field.
    TANDS(exponent, magnitude, 0x7f800000u);
    TMAXS(scale, exponent, 0x04000000u);
    TSUBS(scale, scale, 0x04000000u);
    // reciprocal = 2^(127 - scale). A scale that underflows to zero clears the
    // whole group, and a non-finite peak keeps the reserved 255 encoding.
    TEXPANDS(special, 0x7f000000u);
    TSUB(reciprocal, special, scale);
    TCMPS<CmpMode::EQ>(mask, scale, 0u);
    TEXPANDS(special, 0u);
    TSEL(reciprocal, mask, special, reciprocal);
    // 2^-127 is the FP32 spelling of E8M0 byte 0; the field itself is zero.
    TEXPANDS(special, 0x00400000u);
    TSEL(scale, mask, special, scale);
    // NaN, unlike +inf, encodes as 255 whether or not the conversion saturates.
    TCMPS<CmpMode::EQ>(mask, exponent, 0x7f800000u);
    TEXPANDS(special, 0x7fc00000u);
    TSEL(reciprocal, mask, special, reciprocal);
    TSEL(scale, mask, special, scale);
    TCVT(activation, rounded);
    auto factor = reinterpret_tile<float>(reciprocal);
    TROWEXPANDMUL(scaled, activation, factor);
    TMAXS(low, scaled, -448.f);
    TMINS(clipped, low, 448.f);
    auto field = reinterpret_tile<float>(scale);
    TCVT(code, field);
}

using WoBLeft = CubeTileM32<__fp8_e4m3, 8, 128>;
using WoBLeftScale = CubeTileM32<__fp8_e8m0, 8, 4>;
using ScaleFields = M32<uint32_t, 4, 4>;

// Each PE publishes its MX32 group through a shared tile register and reads
// group k back from PE k, so the K128 left operand never passes through SRAM.
// Slots fill in ordinal order, and the code assembly produces the K128 operand
// used by WO-B.
__attribute__((always_inline)) static WoBLeft gather_codes(Clipped &clipped) {
    Clipped g0, g1, g2, g3;
    dsv41::relay_core4(g0, g1, g2, g3, clipped);
    using Part = CubeTileM32<__fp8_e4m3, 8, 32>;
    TileWriter<WoBLeft> codes;
    constexpr unsigned cells = Part::LogicalTileBytes / 128;
    auto c0 = codes.first<Part>(0);
    TCVT(c0, g0);
    auto c1 = codes.middle<Part>(cells);
    TCVT(c1, g1);
    auto c2 = codes.middle<Part>(2 * cells);
    TCVT(c2, g2);
    auto c3 = codes.last<Part>(3 * cells);
    TCVT(c3, g3);
    return codes.finish();
}

// PE p owns scale column p. Merge the disjoint FP32 bit fields in registers.
// A second shared assembly can alias the codes parent on the pinned Core4
// simulator, so this relay uses fresh shared tile registers. TMOV and TOR
// preserve every bit.
__attribute__((always_inline)) static ScaleFields gather_scales(Col32<float> &code, unsigned pe) {
    CubeTileM32<uint32_t, 32, 4, 8, 4> columns;
    TCI(columns, 0u);
    ScaleFields expanded, local;
    PredicateTile<ScaleFields> mask;
    TCMPS<CmpMode::EQ>(mask, columns, pe);
    auto scale = reinterpret_tile<uint32_t>(code);
    Col32<uint32_t> bits;
    TCVT(bits, scale);
    TROWEXPAND(expanded, bits);
    TEXPANDS(local, 0u);
    TSEL(local, mask, expanded, local);

    ScaleFields g0, g1, g2, g3, low, high, result;
    dsv41::relay_core4(g0, g1, g2, g3, local);
    TOR(low, g0, g1);
    TOR(high, g2, g3);
    TOR(result, low, high);
    return result;
}

// 32 WO-B output channels from col, over this core's whole K128.
__attribute__((always_inline)) static void
wo_b_block(__fp8_e4m3 *wb, __fp8_e8m0 *sb, float *partial, unsigned col, WoBLeft &x, WoBLeftScale &xs) {
    CubeTileN8<__fp8_e4m3, 128, 32> w;
    CubeTileM32<__fp8_e8m0, 32, 4> ws;
    CubeAccumulatorM32<float, 8, 32> acc;
    global_tensor<__fp8_e4m3, RowMajor<128, 5120>> mw(wb + col);
    global_tensor<__fp8_e8m0, RowMajor<32, 4>> mws(sb + 4 * col);
    TLOAD(w, mw);
    TLOAD(ws, mws);
    TMATMUL_MX(acc, x, xs, w, ws);
    global_tensor<float, RowMajor<8, 5120>> out(partial + col);
    TSTORE(out, acc);
}

// Physical M32 is 32 rows. ValidRow 8 matches the eight tokens and keeps the
// descriptor on a full cell, so the BF16 round can stay in the accumulator.
using WideAcc = Tile<Location::Acc, float, 32, 32, BLayout::CubeM32, 8, 32>;

template <bool Compensated, unsigned K, unsigned Panel = 0>
__attribute__((always_inline)) static void wo_a_panel(
    __fp8_e4m3 *codes, __fp8_e8m0 *scales, __fp8_e4m3 *wa, __fp8_e8m0 *sa, unsigned col, WideAcc &previous,
    WideAcc &correction, Rounded &rounded
) {
    using F8 = __fp8_e4m3;
    using E8 = __fp8_e8m0;
    CubeTileM32<F8, 8, 128> x;
    CubeTileM32<E8, 8, 4> xs;
    CubeTileN8<F8, 128, 32> w;
    CubeTileM32<E8, 32, 4> ws;
    WideAcc result;
    global_tensor<F8, RowMajor<8, K>> mx(codes + Panel * 128);
    global_tensor<E8, RowMajor<8, K / 32>> ms(scales + Panel * 4);
    global_tensor<F8, RowMajor<128, 128>> mw(wa + Panel * 128 * 128 + col);
    global_tensor<E8, RowMajor<32, K / 32>> mws(sa + col * (K / 32) + Panel * 4);
    TLOAD(x, mx);
    TLOAD(xs, ms);
    TLOAD(w, mw);
    TLOAD(ws, mws);
    if constexpr (Panel == 0) {
        TMATMUL_MX(result, x, xs, w, ws);
        if constexpr (Compensated) TEXPANDS(correction, 0.0f);
    } else if constexpr (!Compensated) {
        TMATMUL_MX_ACC(result, previous, x, xs, w, ws, fixp::Options<FixpAttr::keep_acc()>{});
    } else {
        // TwoSum retains the low bits of each K128 addition until the final BF16 round.
        WideAcc panel, panel_hi, sum_hi, sum_lo, panel_lo, error;
        TMATMUL_MX(panel, x, xs, w, ws);
        TADD(result, previous, panel);
        TSUB(panel_hi, result, previous);
        TSUB(sum_hi, result, panel_hi);
        TSUB(sum_lo, previous, sum_hi);
        TSUB(panel_lo, panel, panel_hi);
        TADD(error, sum_lo, panel_lo);
        TADD(correction, correction, error);
    }
    if constexpr ((Panel + 1) * 128 < K) {
        wo_a_panel<Compensated, K, Panel + 1>(codes, scales, wa, sa, col, result, correction, rounded);
    } else if constexpr (Compensated) {
        WideAcc total;
        TADD(total, result, correction);
        TCVT<LINX_RNE>(rounded, total);
    } else {
        TCVT<LINX_RNE>(rounded, result);
    }
}

template <bool Compensated>
static void project(
    unsigned pe, __fp8_e4m3 *codes, __fp8_e8m0 *scales, __fp8_e4m3 *wa, __fp8_e8m0 *sa, __fp8_e4m3 *wb, __fp8_e8m0 *sb,
    float *partial
) {
    WideAcc unused, correction;
    Rounded rounded;
    wo_a_panel<Compensated, 4096>(codes, scales, wa, sa, 32 * pe, unused, correction, rounded);
    Clipped clipped;
    Col32<float> code;
    quantize_tile(rounded, clipped, code);
    WoBLeft x = gather_codes(clipped);
    ScaleFields fields = gather_scales(code, pe);
    auto field = reinterpret_tile<float>(fields);
    // PE p owns the 32-column blocks b with b % 4 == p, so the PE that reduces
    // a block on its owner wrote it on every producer.
    // Tile operands are addressed among the 16 most recent results. Each block
    // adds three, so the left operands, renewed once per pass, reach five blocks.
    for (unsigned col = 32 * pe; col < 5120; col += 5 * 128) {
        // Each field holds 2^(scale-127), which E8M0 encodes as the byte itself.
        // The compiler cannot carry an E8M0 Left tile across iterations, so the
        // conversion is redone here.
        WoBLeftScale xs;
        TCVT(xs, field);
        wo_b_block(wb, sb, partial, col, x, xs);
        wo_b_block(wb, sb, partial, col + 128, x, xs);
        wo_b_block(wb, sb, partial, col + 256, x, xs);
        wo_b_block(wb, sb, partial, col + 384, x, xs);
        wo_b_block(wb, sb, partial, col + 512, x, xs);
    }
}

static uint8_t *bytes(int64_t arg) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(arg);
    return reinterpret_cast<uint8_t *>(tensor.buffer.addr) + tensor.start_offset * get_element_size(tensor.dtype);
}
}  // namespace

#include <wse/pipe_sync.h>

template <bool Compensated>
static void wo_entry(int64_t *args) {
    const unsigned owner = args[8], projection = args[9], id = args[10], pe = get_pe_id();
    const uint64_t word = static_cast<uint64_t>(args[11]);
    const bool has_exchange = (word & 1u) != 0;
    const unsigned in_send_count = static_cast<unsigned>((word >> 8) & 0xffu);
    const uint32_t local_core = static_cast<uint32_t>((word >> 16) & 0xffu);
    const uint32_t device = static_cast<uint32_t>(word >> 32);
    auto push_in_sends = [&]() {
        for (unsigned i = 0; i < in_send_count; ++i) {
            const uint64_t w0 = static_cast<uint64_t>(args[12 + 2 * i]);
            const uint64_t w1 = static_cast<uint64_t>(args[13 + 2 * i]);
            const uint32_t src_off = static_cast<uint32_t>(w0);
            const uint32_t dst_off = static_cast<uint32_t>(w0 >> 32);
            const uint32_t notify_off = static_cast<uint32_t>(w1);
            const uint32_t dst_core = static_cast<uint32_t>((w1 >> 32) & 0xffu);
            const uint32_t bytes_len = static_cast<uint32_t>(w1 >> 40);
            wse::CollectiveGroup<2> pair{0u, {{{device, local_core}, {device, dst_core}}}};
            const wse::AllToAllVSend send{1u, src_off, dst_off, bytes_len, notify_off};
            wse::alltoallv(args, pair, &send, 1u, {});
        }
    };
    if (owner == 80) {
        if (!pe && in_send_count) push_in_sends();
        return;
    }
    auto *arena = bytes(args[0]);
    const auto size = projection < 64 ? reinterpret_cast<const Tensor *>(args[0])->nbytes() - layout::Workspace : 0;
    auto *ws = arena + size;
    auto barrier = wse::init_group(args, id);
    operator_linx::invoke(args, [&] {
        const bool transfer = size > layout::PartialBytes;
        if (has_exchange) {
            pipe_sync();
            barrier.sync();
            if (!pe) {
                if (in_send_count) push_in_sends();
                const auto *in_meta = reinterpret_cast<const uint32_t *>(ws + layout::InputPlan + 16);
                const uint32_t expected = in_meta[0];
                if (expected) {
                    const uint32_t notify_off = in_meta[4];
                    const uint32_t meta_core = in_meta[5];
                    wse::CollectiveGroup<2> pair{1u, {{{device, in_meta[2]}, {device, meta_core}}}};
                    wse::alltoallv(args, pair, nullptr, 0u, {notify_off, expected});
                }
            }
            pipe_sync();
            barrier.sync();
        }
        if (projection < 64) {
            project<Compensated>(
                pe, reinterpret_cast<__fp8_e4m3 *>(transfer ? arena + layout::PartialBytes : bytes(args[1])),
                reinterpret_cast<__fp8_e8m0 *>(transfer ? arena + layout::PartialBytes + 32768 : bytes(args[2])),
                reinterpret_cast<__fp8_e4m3 *>(bytes(args[3])), reinterpret_cast<__fp8_e8m0 *>(bytes(args[4])),
                reinterpret_cast<__fp8_e4m3 *>(bytes(args[5])), reinterpret_cast<__fp8_e8m0 *>(bytes(args[6])),
                reinterpret_cast<float *>(arena)
            );
        }
        pipe_sync();
        barrier.sync();
        if (!pe) {
            struct OutHeader {
                uint32_t send_count;
                wse::AllToAllVReceive recv;
                wse::CollectiveGroup<80> group;
            };
            if (projection < 64) {
                const auto *plan = ws + layout::OutputPlan + 64;
                const auto &hdr = *reinterpret_cast<const OutHeader *>(plan);
                const auto *sends = reinterpret_cast<const wse::AllToAllVSend *>(plan + sizeof(OutHeader));
                wse::alltoallv(args, hdr.group, sends, hdr.send_count, hdr.recv);
            } else {
                const auto *header = bytes(args[1]);
                const auto &group = *reinterpret_cast<const wse::CollectiveGroup<80> *>(bytes(args[2]));
                const auto &recv = *reinterpret_cast<const wse::AllToAllVReceive *>(header + offsetof(OutHeader, recv));
                wse::alltoallv(args, group, nullptr, *reinterpret_cast<const uint32_t *>(header), recv);
            }
        }
        pipe_sync();
        wse::init_block_group(args).sync();
        if ((pe >> 1) == (owner & 1)) {
            using Sum = pto::VecTileM32<float, 32, 32, 8, 32>;
            using Memory = pto::global_tensor<float, pto::RowMajor<8, 64>>;
            const unsigned half = 32 * (pe & 1);
            auto rows = [&](unsigned r) {
                auto *base = projection < 64 ? ws + layout::Rows + r * 2048 : bytes(args[3 + r / 16]) + (r % 16) * 2048;
                return reinterpret_cast<float *>(base) + half;
            };
            Sum total, correction;
            Memory first(rows(0));
            pto::TLOAD(total, first);
            if constexpr (Compensated) pto::TEXPANDS(correction, 0.0f);
            for (unsigned r = 1; r < 64; ++r) {
                Sum next;
                Memory value(rows(r));
                pto::TLOAD(next, value);
                if constexpr (Compensated) {
                    Sum result, panel_hi, sum_hi, sum_lo, panel_lo, error;
                    pto::TADD(result, total, next);
                    pto::TSUB(panel_hi, result, total);
                    pto::TSUB(sum_hi, result, panel_hi);
                    pto::TSUB(sum_lo, total, sum_hi);
                    pto::TSUB(panel_lo, next, panel_hi);
                    pto::TADD(error, sum_lo, panel_lo);
                    pto::TADD(correction, correction, error);
                    total = result;
                } else {
                    pto::TADD(total, total, next);
                }
            }
            if constexpr (Compensated) {
                Sum combined;
                pto::TADD(combined, total, correction);
                total = combined;
            }
            pto::VecTileM32<__bf16, 32, 32, 8, 32> rounded;
            pto::TCVT(rounded, total);
            pto::global_tensor<__bf16, pto::RowMajor<8, 64>> target(reinterpret_cast<__bf16 *>(bytes(args[7])) + half);
            pto::TSTORE(target, rounded);
        }
        pipe_sync();
        barrier.sync();
    });
}
