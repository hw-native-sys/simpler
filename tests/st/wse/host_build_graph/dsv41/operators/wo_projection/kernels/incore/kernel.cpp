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
#include <algorithm>
#include <array>
#include <cstring>
#include "tensor.h"
#include "intrinsic.h"
#include <wse/collective.h>
#include "../../../../common/collective_group.h"
#include <wse/group.h>
#include <wse/pipe_sync.h>
#include "../orchestration/layout.h"
#include "../../../../common/mx_tile.h"
#include "../../../../common/shared_relay.h"
#include "../../../../common/linx_core_context.h"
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

using WoBLeft = CubeTileM32<dsv41::F8, 8, 128>;
using WoBLeftScale = CubeTileM32<dsv41::E8, 8, 4>;
using ScaleFields = M32<uint32_t, 4, 4>;

// Each PE publishes its MX32 group through a shared tile register and reads
// group k back from PE k, so the K128 left operand never passes through SRAM.
// Slots fill in ordinal order, and the code assembly produces the K128 operand
// used by WO-B.
__attribute__((always_inline)) static WoBLeft gather_codes(Clipped &clipped) {
    Clipped g0, g1, g2, g3;
    dsv41::relay_core4(g0, g1, g2, g3, clipped);
    using Part = CubeTileM32<dsv41::F8, 8, 32>;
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
wo_b_block(dsv41::F8 *wb, dsv41::E8 *sb, float *partial, unsigned col, WoBLeft &x, WoBLeftScale &xs) {
    CubeTileN8<dsv41::F8, 128, 32> w;
    CubeTileM32<dsv41::E8, 32, 4> ws;
    dsv41::Acc acc;
    global_tensor<dsv41::F8, RowMajor<128, 5120>> mw(wb + col);
    global_tensor<dsv41::E8, RowMajor<32, 4>> mws(sb + 4 * col);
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
    dsv41::F8 *codes, dsv41::E8 *scales, dsv41::F8 *wa, dsv41::E8 *sa, unsigned col, WideAcc &previous,
    WideAcc &correction, Rounded &rounded
) {
    using F8 = dsv41::F8;
    using E8 = dsv41::E8;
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
    unsigned pe, dsv41::F8 *codes, dsv41::E8 *scales, dsv41::F8 *wa, dsv41::E8 *sa, dsv41::F8 *wb, dsv41::E8 *sb,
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
    return reinterpret_cast<uint8_t *>(tensor.buffer.addr) + tensor.start_offset;
}
struct WoTable {
    uint32_t is_proj;
    uint32_t is_hub;
    uint32_t rs_rank;
    uint32_t pad;
    uint8_t rs_group_out[16][5];
    uint8_t rs_dest[16][4];
    std::array<uint32_t, 64> rs_indices;
    std::array<wse::CollectiveBuffer, 64> rs_buffers;
    std::array<uint32_t, 4> gather_indices;
    std::array<wse::CollectiveBuffer, 4> gather_buffers;
    std::array<uint32_t, 5> scatter_indices;
    std::array<wse::CollectiveBuffer, 5> scatter_buffers;
};
static_assert(sizeof(WoTable) <= layout::TABLE_BYTES);

// V8: reduce_scatter<double>(64, SUM, 5,120 B) -> BF16 -> 16x gather(4, 1,280 B) -> re-slice -> 16x scatter(5, 1,024
// B).
static void exchange_partials(
    int64_t *args, wse::Group group, const wse::BlockGroup &block, uint8_t *arena, uint8_t *comm, unsigned projection,
    unsigned pe
) {
    const auto &tbl = *reinterpret_cast<const WoTable *>(bytes(args[1]));
    const bool produces = projection < layout::PRODUCERS;
    if (produces) {
        const auto *partial = reinterpret_cast<const float *>(arena + layout::PARTIAL);
        auto copy_f64 = [](double *dst_p, const float *src_p, unsigned count) {
            for (unsigned i = 0; i < count; ++i)
                dst_p[i] = static_cast<double>(src_p[i]);
        };
        for (unsigned grp = pe; grp < 16; grp += 4) {
            const uint8_t *r = tbl.rs_group_out[grp];
            const uint8_t *dst = tbl.rs_dest[grp];
            auto *d0 = reinterpret_cast<double *>(comm + layout::RS_SRC + unsigned(dst[0]) * layout::RS_BLOCK_BYTES);
            auto *d1 = reinterpret_cast<double *>(comm + layout::RS_SRC + unsigned(dst[1]) * layout::RS_BLOCK_BYTES);
            auto *d2 = reinterpret_cast<double *>(comm + layout::RS_SRC + unsigned(dst[2]) * layout::RS_BLOCK_BYTES);
            auto *d3 = reinterpret_cast<double *>(comm + layout::RS_SRC + unsigned(dst[3]) * layout::RS_BLOCK_BYTES);
            for (unsigned t = 0; t < 8; ++t) {
                const float *row = partial + t * 5120u;
                const float *p0 = row + unsigned(r[0]) * 64u;
                const float *p1 = row + unsigned(r[1]) * 64u;
                const float *p2 = row + unsigned(r[2]) * 64u;
                const float *p3 = row + unsigned(r[3]) * 64u;
                const float *p4 = row + unsigned(r[4]) * 64u;
                copy_f64(d0 + t * 80u, p0, 64u);
                copy_f64(d0 + t * 80u + 64u, p1, 16u);
                copy_f64(d1 + t * 80u, p1 + 16u, 48u);
                copy_f64(d1 + t * 80u + 48u, p2, 32u);
                copy_f64(d2 + t * 80u, p2 + 32u, 32u);
                copy_f64(d2 + t * 80u + 32u, p3, 48u);
                copy_f64(d3 + t * 80u, p3 + 48u, 16u);
                copy_f64(d3 + t * 80u + 16u, p4, 64u);
            }
        }
        pipe_sync();
    }
    block.sync();
    if (produces && pe == 0) {
        wse::reduce_scatter<double>(
            args, dsv41::collective_group(group, tbl.rs_indices), tbl.rs_buffers, layout::RS_BLOCK_BYTES,
            wse::ReduceOp::SUM
        );
    }
    pipe_sync();
    block.sync();
    if (produces) {
        const auto *src_d = reinterpret_cast<const double *>(comm + layout::RS_DST);
        auto *tmp_f = reinterpret_cast<float *>(comm + layout::F32_TMP);
        auto *dst_b = reinterpret_cast<__bf16 *>(comm + layout::BF16_SHARD);
        for (unsigned c = pe * 160u; c < (pe + 1u) * 160u; ++c)
            tmp_f[c] = static_cast<float>(src_d[c]);
        pipe_sync();
        for (unsigned c = pe * 160u; c < (pe + 1u) * 160u; c += 32u) {
            global_tensor<float, RowMajor<1, 32>> src(tmp_f + c);
            global_tensor<__bf16, RowMajor<1, 32>> dst(dst_b + c);
            VecTileM16<float, 1, 32> v;
            VecTileM16<__bf16, 1, 32> rounded;
            TLOAD(v, src);
            TCVT(rounded, v);
            TSTORE(dst, rounded);
        }
        pipe_sync();
    }
    block.sync();
    if (pe == 0) {
        if (produces) {
            wse::gather(args, dsv41::collective_group(group, tbl.gather_indices), tbl.gather_buffers, 1280u);
        }
        if (tbl.is_hub) {
            pipe_sync();
            const auto *g0 = comm + layout::GATHER_DST + 0 * 1280u;
            const auto *g1 = comm + layout::GATHER_DST + 1 * 1280u;
            const auto *g2 = comm + layout::GATHER_DST + 2 * 1280u;
            const auto *g3 = comm + layout::GATHER_DST + 3 * 1280u;
            auto *s0 = comm + layout::SCATTER_SRC + 0 * 1024u;
            auto *s1 = comm + layout::SCATTER_SRC + 1 * 1024u;
            auto *s2 = comm + layout::SCATTER_SRC + 2 * 1024u;
            auto *s3 = comm + layout::SCATTER_SRC + 3 * 1024u;
            auto *s4 = comm + layout::SCATTER_SRC + 4 * 1024u;
            for (unsigned t = 0; t < 8; ++t) {
                std::memcpy(s0 + t * 128u, g0 + t * 160u, 128u);
                std::memcpy(s1 + t * 128u, g0 + t * 160u + 128u, 32u);
                std::memcpy(s1 + t * 128u + 32u, g1 + t * 160u, 96u);
                std::memcpy(s2 + t * 128u, g1 + t * 160u + 96u, 64u);
                std::memcpy(s2 + t * 128u + 64u, g2 + t * 160u, 64u);
                std::memcpy(s3 + t * 128u, g2 + t * 160u + 64u, 96u);
                std::memcpy(s3 + t * 128u + 96u, g3 + t * 160u, 32u);
                std::memcpy(s4 + t * 128u, g3 + t * 160u + 32u, 128u);
            }
            pipe_sync();
        }
        wse::scatter(args, dsv41::collective_group(group, tbl.scatter_indices), tbl.scatter_buffers, 1024u);
    }
    pipe_sync();
}
}  // namespace

template <bool Compensated>
static void wo_entry(int64_t *args) {
    const unsigned owner = args[9], projection = args[10], id = args[11], exchange = args[12], pe = get_pe_id();
    auto group = wse::init_group(args, id);
    auto block = wse::init_block_group(args);
    operator_linx::invoke(args, [&] {
        auto *arena = bytes(args[0]);
        const auto arena_size = reinterpret_cast<const Tensor *>(args[0])->shapes[0];
        auto *comm = owner < layout::RANKS ? arena + (arena_size - layout::COMM_BYTES) : nullptr;
        auto *plan = bytes(args[8]);
        pipe_sync();
        group.sync();
        if (exchange) {
            if (pe == 0) {
                static constexpr auto indices = [] {
                    std::array<uint32_t, 120> ranks{};
                    for (unsigned i = 0; i < 120; ++i)
                        ranks[i] = 4 * i;
                    return ranks;
                }();
                const auto *words = reinterpret_cast<const uint32_t *>(plan);
                const auto *sends = reinterpret_cast<const wse::AllToAllVSend *>(words + 3);
                wse::alltoallv(args, dsv41::collective_group(group, indices), sends, words[0], {words[1], words[2]});
            }
            if (owner >= layout::RANKS) return;
            block.sync();
        }
        const bool transfer = arena_size > layout::SCRATCH + layout::COMM_BYTES;
        if (projection < 64) {
            project<Compensated>(
                pe, reinterpret_cast<dsv41::F8 *>(transfer ? arena + layout::SCRATCH : bytes(args[2])),
                reinterpret_cast<dsv41::E8 *>(transfer ? arena + layout::SCRATCH + 32768 : bytes(args[3])),
                reinterpret_cast<dsv41::F8 *>(bytes(args[4])), reinterpret_cast<dsv41::E8 *>(bytes(args[5])),
                reinterpret_cast<dsv41::F8 *>(bytes(args[6])), reinterpret_cast<dsv41::E8 *>(bytes(args[7])),
                reinterpret_cast<float *>(arena + layout::PARTIAL)
            );
            pipe_sync();
            block.sync();
        }
        exchange_partials(args, group, block, arena, comm, projection, pe);
    });
}
