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

namespace expert120 {
using namespace pto;
using BF = __bf16;
using F8 = __fp8_e4m3;
using E8 = __fp8_e8m0;
using F4 = __fp4_e2m1x2;
}  // namespace expert120

#include "tensor.h"
#include "intrinsic.h"
#include <wse/collective.h>
#include <wse/pipe_sync.h>

namespace expert120 {
// All four PEs advance through the same K128 panels. Only the owning PE
// reads the activation and MX scales from SRAM for each M8 row block.
template <unsigned K>
__attribute__((always_inline)) inline void
load_panel(CubeTileM32<F8, 8, 128> &x, CubeTileM32<E8, 8, 4> &xs, F8 *q, E8 *s, bool active = true) {
    global_tensor<F8, RowMajor<8, K>> input(q);
    global_tensor<E8, RowMajor<8, K / 32>> scales(s);
    SharedTile<SharedMatrixLeft<F8, 8, 128>> codes;
    SharedTile<SharedMatrixLeft<E8, 8, 32, 8, 4>> factors;
    TLOAD<1>(codes, input);
    TLOAD<1>(factors, scales);
    if (active) {
        TMOV(x, codes);
        TMOV(xs, factors);
    }
}
}  // namespace expert120

namespace up {
using namespace expert120;
using ProjectionTile = CubeAccumulatorM32<float, 8, 32>;

template <bool Compensated>
struct Projection {
    ProjectionTile value;
};
template <>
struct Projection<true> {
    ProjectionTile value;
    ProjectionTile residual;
};

// TwoSum keeps the FP32 bits lost when combining K128 panel results.
__attribute__((always_inline)) static inline void
two_sum(ProjectionTile &value, ProjectionTile &error, ProjectionTile &left, ProjectionTile &right) {
    ProjectionTile right_high, left_high, left_low, right_low;
    TADD(value, left, right);
    TSUB(right_high, value, left);
    TSUB(left_high, value, right_high);
    TSUB(left_low, left, left_high);
    TSUB(right_low, right, right_high);
    TADD(error, left_low, right_low);
}

__attribute__((always_inline)) static inline void prepare_bf16_rounding(Projection<true> &projection) {
    ProjectionTile value, remainder;
    two_sum(value, remainder, projection.value, projection.residual);

    // An FP32 midpoint is equidistant from its adjacent BF16 values.
    // The residual selects a side. A zero residual keeps the midpoint so
    // the subsequent nearest-even conversion can handle the exact tie.
    CubeAccumulatorM32<BF, 8, 32> lower_bf, upper_bf;
    ProjectionTile lower, upper, to_lower, to_upper, distance_delta;
    PredicateTile<ProjectionTile> midpoint, positive, negative;
    ProjectionTile directed;
    TCVT<LINX_RDN>(lower_bf, value);
    TCVT<LINX_RUP>(upper_bf, value);
    TCVT(lower, lower_bf);
    TCVT(upper, upper_bf);
    TSUB(to_lower, value, lower);
    TSUB(to_upper, upper, value);
    TSUB(distance_delta, to_lower, to_upper);
    TCMPS<CmpMode::EQ>(midpoint, distance_delta, 0.0f);
    TCMPS<CmpMode::GT>(positive, remainder, 0.0f);
    TCMPS<CmpMode::LT>(negative, remainder, 0.0f);
    directed = value;
    TSEL(directed, positive, upper, directed);
    TSEL(directed, negative, lower, directed);
    TSEL(value, midpoint, directed, value);
    projection.value = value;
}

template <unsigned Panel, bool Compensated, class X, class XS, class W, class WS>
__attribute__((always_inline)) static inline void
accumulate_projection(Projection<Compensated> &output, Projection<Compensated> &previous, X &x, XS &xs, W &w, WS &ws) {
    if constexpr (Panel == 0) {
        TMATMUL_MX(output.value, x, xs, w, ws);
        if constexpr (Compensated) TEXPANDS(output.residual, 0.0f);
    } else if constexpr (Compensated) {
        ProjectionTile partial, error;
        TMATMUL_MX(partial, x, xs, w, ws);
        two_sum(output.value, error, previous.value, partial);
        TADD(output.residual, previous.residual, error);
    } else if constexpr (std::is_same_v<W, CubeTileN8<F4, 128, 32>>) {
        TMATMUL_MX_ACC(output.value, previous.value, x, xs, w, ws, fixp::Options<FixpAttr::keep_acc()>{});
    } else {
        // The shared expert and FP32 SwiGLU paths use panel_dot. MX_ACC
        // would seed the panel's first FMA with the previous sum.
        TMATMUL_MX(output.value, x, xs, w, ws);
        TADD(output.value, output.value, previous.value);
    }
}

template <unsigned Width>
__attribute__((always_inline)) static inline void
activate_quantize(F8 *hq, E8 *hs, unsigned row, unsigned column, ProjectionTile &gate, ProjectionTile &up) {
    CubeAccumulatorM32<float, 8, 32> gc, ul, uc, neg, exponent, denominator, silu, hidden;
    CubeAccumulatorM32<float, 8, 32> absolute, bound, raw_scale, normalized, lo, hi;
    CubeAccumulatorM32<float, 8, 32, 8, 1> maximum, scale;
    CubeAccumulatorM32<E8, 8, 32, 8, 1> encoded_scale;
    CubeAccumulatorM32<F8, 8, 32> codes;
    // Match Recipes by rounding Gate/Up FP32 accumulators to BF16 with ties to even
    // before SwiGLU, then converting back to FP32 and continuing computation in the accumulator tiles.
    CubeAccumulatorM32<BF, 8, 32> gate_bf, up_bf;
    TCVT<LINX_RNE>(gate_bf, gate);
    TCVT<LINX_RNE>(up_bf, up);
    TCVT(gate, gate_bf);
    TCVT(up, up_bf);
    TMINS(gc, gate, 10.f);
    TMAXS(ul, up, -10.f);
    TMINS(uc, ul, 10.f);
    TNEG(neg, gc);
    TEXP(exponent, neg);
    TADDS(denominator, exponent, 1.f);
    TDIV(silu, gc, denominator);
    TMUL(hidden, silu, uc);
    // Match the golden's positive-zero normalization before MXFP8 grouping.
    TADDS(hidden, hidden, 0.f);
    // Bound and scale before reduction: MAX commutes with these monotonic
    // FP32 operations, while the reduced CUBE carrier retains its wide columns.
    TABS(absolute, hidden);
    TMAXS(bound, absolute, .0001f);
    TMULS(raw_scale, bound, 1.f / 448.f);
    TROWMAX(maximum, raw_scale);
    TCVT<LINX_RUP>(encoded_scale, maximum);
    TCVT(scale, encoded_scale);
    TROWEXPANDDIV(normalized, hidden, scale);
    TMAXS(lo, normalized, -448.f);
    TMINS(hi, lo, 448.f);
    TCVT(codes, hi);
    global_tensor<F8, RowMajor<8, Width>> code_output(hq + row * Width + column);
    global_tensor<E8, RowMajor<8, Width / 32>> scale_output(hs + row * (Width / 32) + column / 32);
    TSTORE(code_output, codes);
    TSTORE(scale_output, encoded_scale);
}

template <class W, unsigned Width, bool Compensated, unsigned P>
__attribute__((always_inline)) static inline void gate_up_pair(
    F8 *input_q, E8 *input_s, uint8_t *gate_w, E8 *gate_s, uint8_t *up_w, E8 *up_s, F8 *hq, E8 *hs, unsigned row,
    unsigned column, Projection<Compensated> &previous_gate, Projection<Compensated> &previous_up,
    Projection<Compensated> &gate, Projection<Compensated> &up
) {
    constexpr unsigned pack = std::is_same_v<W, F4> ? 2 : 1;
    {
        CubeTileM32<F8, 8, 128> x;
        CubeTileM32<E8, 8, 4> xs;
        CubeTileN8<W, 128, 32> w;
        CubeTileM32<E8, 32, 4> ws;
        load_panel<5120>(x, xs, input_q + row * 5120 + P * 128, input_s + row * 160 + P * 4, column < Width);
        if (column < Width) {
            global_tensor<W, RowMajor<128, Width>> gate_weight(
                reinterpret_cast<W *>(gate_w + (P * 128 * Width + column) / pack)
            );
            global_tensor<E8, RowMajor<32, 160>> gate_scale(gate_s + column * 160 + P * 4);
            TLOAD(w, gate_weight);
            TLOAD(ws, gate_scale);
            accumulate_projection<P>(gate, previous_gate, x, xs, w, ws);
            global_tensor<W, RowMajor<128, Width>> up_weight(
                reinterpret_cast<W *>(up_w + (P * 128 * Width + column) / pack)
            );
            global_tensor<E8, RowMajor<32, 160>> up_scale(up_s + column * 160 + P * 4);
            TLOAD(w, up_weight);
            TLOAD(ws, up_scale);
            accumulate_projection<P>(up, previous_up, x, xs, w, ws);
        }
    }
    if constexpr (P + 1 < 40)
        gate_up_pair<W, Width, Compensated, P + 1>(
            input_q, input_s, gate_w, gate_s, up_w, up_s, hq, hs, row, column, gate, up, previous_gate, previous_up
        );
    else if (column < Width) {
        if constexpr (Compensated) {
            prepare_bf16_rounding(gate);
            prepare_bf16_rounding(up);
        }
        activate_quantize<Width>(hq, hs, row, column, gate.value, up.value);
    }
}

template <class W, unsigned Width, bool Compensated>
static void project(
    F8 *input_q, E8 *input_s, uint8_t *gate_w, E8 *gate_s, uint8_t *up_w, E8 *up_s, F8 *hq, E8 *hs, unsigned pe,
    unsigned rows
) {
    const unsigned column = pe * 32;
    for (unsigned row = 0; row < rows; row += 8) {
        // Alternate accumulators so the 40 unrolled panels have bounded live storage.
        Projection<Compensated> gate, up, next_gate, next_up;
        gate_up_pair<W, Width, Compensated, 0>(
            input_q, input_s, gate_w, gate_s, up_w, up_s, hq, hs, row, column, gate, up, next_gate, next_up
        );
    }
}

template <bool Compensated>
static void project_activate_quantize(
    F8 *input_q, E8 *input_s, uint8_t *gate_w, E8 *gate_s, uint8_t *up_w, E8 *up_s, F8 *hq, E8 *hs, unsigned pe,
    unsigned slot, const uint64_t *count
) {
    if (!slot) return;
    const unsigned rows = *count;
    if (slot == 4) project<F8, 64, Compensated>(input_q, input_s, gate_w, gate_s, up_w, up_s, hq, hs, pe, rows);
    else project<F4, 96, Compensated>(input_q, input_s, gate_w, gate_s, up_w, up_s, hq, hs, pe, rows);
}

}  // namespace up

namespace down {
using namespace expert120;
struct Origin {
    uint32_t rank, token;
};
static_assert(sizeof(Origin) == 8);
struct Expert {
    const Origin *origins;
    const uint64_t *count;
    F8 *q;
    E8 *s;
    uint8_t *w;
    E8 *ws;
    BF *local;
    BF *output;
};

template <class W, unsigned Width, unsigned P = 0>
__attribute__((always_inline)) static inline void
project_tile(const Expert &e, unsigned pe, unsigned row, CubeAccumulatorM32<float, 8, Width / 4> &previous) {
    constexpr unsigned columns = Width / 4;
    constexpr unsigned pack = std::is_same_v<W, F4> ? 2 : 1;
    const unsigned column = columns * pe;
    CubeTileM32<F8, 8, 128> x;
    CubeTileM32<E8, 8, 4> xs;
    CubeTileN8<W, 128, columns> w;
    CubeTileM32<E8, columns, 4> ws;
    CubeAccumulatorM32<float, 8, columns> result;
    load_panel<2304>(x, xs, e.q + row * 2304 + P * 128, e.s + row * 72 + P * 4);
    global_tensor<W, RowMajor<128, Width>> weight(reinterpret_cast<W *>(e.w + (P * 128 * Width + column) / pack));
    global_tensor<E8, RowMajor<columns, 72>> scale(e.ws + column * 72 + P * 4);
    TLOAD(w, weight);
    TLOAD(ws, scale);
    TMATMUL_MX(result, x, xs, w, ws);
    if constexpr (P != 0) TADD(result, result, previous);
    if constexpr (P + 1 < 18) project_tile<W, Width, P + 1>(e, pe, row, result);
    else {
        CubeAccumulatorM32<BF, 8, columns> output;
        TCVT(output, result);
        global_tensor<BF, RowMajor<8, Width>> dst(e.local + row * Width + column);
        TSTORE(dst, output);
    }
}

template <class W, unsigned Width>
static void project(const Expert &e, unsigned pe, unsigned capacity) {
    const unsigned rows = *e.count;
    for (unsigned row = 0; row < rows; row += 8) {
        CubeAccumulatorM32<float, 8, Width / 4> result;
        project_tile<W, Width>(e, pe, row, result);
    }
    // Each PE owns these columns, including the padded entries of its last tile.
    if (rows < capacity) {
        constexpr unsigned columns = Width / 4;
        VecTileM32<BF, 1, columns> zero;
        TEXPANDS(zero, static_cast<BF>(0.f));
        auto *tail = e.local + rows * Width + pe * columns;
        for (unsigned row = rows; row < capacity; ++row, tail += Width) {
            global_tensor<BF, RowMajor<1, Width>> dst(tail);
            TSTORE(dst, zero);
        }
    }
}

static void project_entry(const Expert *experts, unsigned pe, unsigned capacity) {
    for (unsigned slot = 0; slot < 4; ++slot) {
        const auto &e = experts[slot];
        if (!e.local) continue;
        if (slot == 3) project<F8, 128>(e, pe, capacity);
        else project<F4, 64>(e, pe, capacity);
    }
}

// Preserve the full Down shard for the EP output. The combine exchange
// reads only the eight local rows, packed in token order by one PE per slot.
static void pack_local(const Expert &e, unsigned width, unsigned capacity) {
    constexpr unsigned tokens = 8;
    const auto count = *e.count;
    if (count > capacity) __builtin_trap();
    unsigned seen = 0;
    for (unsigned row = 0; row < count; ++row) {
        const auto origin = e.origins[row];
        if (origin.rank != 0) continue;
        if (origin.token >= tokens || (seen & (1u << origin.token))) __builtin_trap();
        seen |= 1u << origin.token;
        peer::copy_bytes(e.output + origin.token * width, e.local + row * width, width * sizeof(BF));
    }
    if (seen != (1u << tokens) - 1) __builtin_trap();
}

}  // namespace down

#include "../orchestration/layout.h"

template <bool Compensated>
void ffn_entry(int64_t *args) {
    const unsigned capacity = args[6], pe = get_pe_id(), slot = args[8] >> 8, b = args[10];
    if (!capacity) {
        if (!pe) {
            const uint64_t meta = static_cast<uint64_t>(args[7]);
            const uint32_t device = static_cast<uint32_t>(meta & 0xffu);
            const uint32_t src_core = static_cast<uint32_t>((meta >> 8) & 0xffu);
            const uint32_t count = static_cast<uint32_t>((meta >> 16) & 0xffu);
            for (uint32_t i = 0; i < count; ++i) {
                const uint64_t s0 = static_cast<uint64_t>(args[8 + 2 * i]);
                const uint64_t s1 = static_cast<uint64_t>(args[9 + 2 * i]);
                const uint32_t src_off = static_cast<uint32_t>(s0 & 0xffffffffu);
                const uint32_t dst_off = static_cast<uint32_t>(s0 >> 32);
                const uint32_t bytes = static_cast<uint32_t>(s1 & 0xffffffu);
                const uint32_t notify_off = static_cast<uint32_t>((s1 >> 24) & 0xffffffffu);
                const uint32_t dst_core = static_cast<uint32_t>(s1 >> 56);
                wse::CollectiveGroup<2> pair{0u, {{{device, src_core}, {device, dst_core}}}};
                wse::AllToAllVSend send{1u, src_off, dst_off, bytes, notify_off};
                wse::alltoallv(args, pair, &send, 1u, {0u, 0u});
            }
        }
        pipe_sync();
        return;
    }
    const bool keep = args[7], root = b % 30 == 0;
    const auto bytes = [&](unsigned index) {
        const auto &t = *reinterpret_cast<const Tensor *>(args[index]);
        return reinterpret_cast<uint8_t *>(t.buffer.addr + t.start_offset);
    };
    const bool preloaded = args[11];
    const bool extra = preloaded && dsv41::ffn::extra_counts(b);
    const unsigned local_slot = args[12];
    const unsigned cuts = 4 - (local_slot != 0) - root - 2 * keep - extra;
    auto *plan_base = bytes(0);
    auto *weights = bytes(1);
    unsigned pos = 2;
    auto *source = local_slot ? bytes(pos++) : nullptr;
    auto *preset = extra ? bytes(pos++) : nullptr;
    auto *output = root ? bytes(pos++) : nullptr;
    auto *local = keep ? bytes(pos++) : nullptr;
    auto *packed = keep ? bytes(pos++) : nullptr;
    const unsigned tail_offset = cuts ? 4096 + 4 * (cuts - 1) : 0;
    auto *tail = cuts ? bytes(5) : plan_base;
    auto at = [&](unsigned offset) {
        return tail + (offset - tail_offset);
    };
    auto *dispatch = args[13] ? at(args[13]) : source;
    dsv41::ffn::ExpertWork layout(b, keep, capacity, preloaded);
    const unsigned up_width = slot == 4 ? 64 : 96;
    const unsigned matrix = slot == 4 ? 327680 : 245760, scale = up_width * 160;
    auto *down_weights = weights + dsv41::ffn::up_bytes_for(slot);
    auto *hidden = slot ? at(layout.hidden) : nullptr;
    using namespace expert120;
    operator_linx::invoke(args, [&] {
        auto phase = wse::init_group(args, args[9]);
        pipe_sync();
        phase.sync();
        const auto &ext = *reinterpret_cast<const dsv41::ffn::ExtDispatchTable *>(plan_base + dsv41::ffn::ExtRecvOff);
        if (ext.has_any_ext) {
            if (!pe) {
                for (uint32_t i = 0; i < ext.count; ++i) {
                    const auto &e = ext.entries[i];
                    wse::CollectiveGroup<2> pair{1u, {{{ext.device, e.src_core}, {ext.device, ext.self_core}}}};
                    wse::alltoallv(args, pair, nullptr, 0u, {e.notify_offset, e.bytes});
                }
            }
            pipe_sync();
            phase.sync();
        }
        auto run_a2a = [&](const uint8_t *plan, unsigned rows, unsigned total) {
            using Header = dsv41::ffn::GroupHeader<120>;
            const auto &hdr = *reinterpret_cast<const Header *>(plan);
            const auto *sends = reinterpret_cast<const wse::AllToAllVSend *>(plan + sizeof(Header));
            auto recv = hdr.recv;
            unsigned count = hdr.send_count;
            if (total) {
                recv.remote_bytes = (recv.remote_bytes / total) * rows;
                count = (count / total) * rows;
            }
            wse::alltoallv(args, hdr.group, sends, count, recv);
        };
        if (!pe) run_a2a(plan_base + 64, 0, 0);
        pipe_sync();
        phase.sync();
        const uint64_t *counts[4]{};
        unsigned count_index = 0;
        for (unsigned i = 0; i < 4; ++i) {
            if (!layout.q[i] && slot != i + 1) continue;
            counts[i] = reinterpret_cast<const uint64_t *>(
                slot == i + 1       ? dispatch + capacity * 5280 :
                preloaded           ? preset + 8 * count_index++ :
                local_slot == i + 1 ? source + capacity * 5280 :
                                      at(layout.count[i])
            );
            if (*counts[i] > capacity) __builtin_trap();
        }
        auto exchange_rows = [&](bool down) {
            using namespace dsv41::ffn;
            CommHeader hdr{};
            for (unsigned i = 0; i < 4; ++i) {
                const auto *word = i + 1 < cuts ? bytes(pos + i) : at(CommHeaderOff + 4 * i);
                hdr.ag_n[i] = *reinterpret_cast<const uint32_t *>(word);
            }
            __builtin_memcpy(hdr.ag_stride, at(CommHeaderOff + 16), sizeof(CommHeader) - 16);
            const uint32_t pack_off = DynBaseOff;
            const uint32_t ag_dst_off = pack_off + PackCapStride * capacity;
            const uint32_t bc_dst_off = ag_dst_off + AgDstCapStride * capacity;
            const uint32_t g_dst_off = DynBaseOff;
            for (unsigned i = 0; i < 4; ++i) {
                const uint64_t rows = counts[i] ? *counts[i] : 0;
                if (!down) {
                    const uint32_t stride = hdr.ag_stride[i];
                    const uint32_t width = (i == 3) ? 64u : 96u;
                    const uint32_t scale_w = width / 32u;
                    if (slot == i + 1 && rows && !pe) {
                        auto *h = hidden;
                        for (uint64_t row = 0; row < rows; ++row) {
                            peer::copy_bytes(at(pack_off) + row * stride, h + row * width, width);
                            peer::copy_bytes(
                                at(pack_off) + row * stride + width, h + capacity * width + row * scale_w, scale_w
                            );
                        }
                        pipe_sync();
                    }
                    if (hdr.ag_n[i] && rows && !pe) {
                        const uint8_t *tbl = at(AgTblOff);
                        if (hdr.ag_n[i] == 24u) {
                            const auto &ag = *reinterpret_cast<const Table<24> *>(tbl);
                            wse::allgather(args, ag.group, ag.buffers, static_cast<uint32_t>(rows * stride));
                        } else {
                            const auto &ag = *reinterpret_cast<const Table<36> *>(tbl);
                            wse::allgather(args, ag.group, ag.buffers, static_cast<uint32_t>(rows * stride));
                        }
                    }
                    pipe_sync();
                    phase.sync();
                    if (hdr.bc_n[i] && rows && !pe) {
                        const uint8_t *tbl = at(BcTblBaseOff) + i * BcTblStride;
                        const uint32_t bc_stride = (i == 3) ? SharedPackStride : RoutedPackStride;
                        const uint32_t full = (i == 3 ? 36u : 24u) * static_cast<uint32_t>(rows * bc_stride);
                        if (hdr.bc_n[i] == 2u) {
                            const auto &bc = *reinterpret_cast<const Table<2> *>(tbl);
                            wse::broadcast(args, bc.group, bc.buffers, full);
                        } else if (hdr.bc_n[i] == 3u) {
                            const auto &bc = *reinterpret_cast<const Table<3> *>(tbl);
                            wse::broadcast(args, bc.group, bc.buffers, full);
                        } else {
                            const auto &bc = *reinterpret_cast<const Table<4> *>(tbl);
                            wse::broadcast(args, bc.group, bc.buffers, full);
                        }
                    }
                    pipe_sync();
                    phase.sync();

                    if (layout.q[i] && rows && !pe) {
                        const uint32_t up_n = (i == 3) ? 36u : 24u;
                        const uint32_t s_pack = (i == 3) ? SharedPackStride : RoutedPackStride;
                        const uint8_t *src_buf = at(hdr.bc_is_root[i] ? ag_dst_off : bc_dst_off);
                        for (uint64_t row = 0; row < rows; ++row) {
                            for (unsigned u = 0; u < up_n; ++u) {
                                const uint8_t *p = src_buf + (u * rows + row) * s_pack;
                                peer::copy_bytes(at(layout.q[i]) + row * 2304u + u * width, p, width);
                                peer::copy_bytes(at(layout.s[i]) + row * 72u + u * scale_w, p + width, scale_w);
                            }
                        }
                    }
                } else {
                    const uint32_t out_bytes = hdr.g_out_bytes[i];
                    if (hdr.g_n[i] && rows && !pe) {
                        const uint8_t *tbl = at(GTblBaseOff) + i * GTblStride;
                        if (hdr.g_n[i] == 80u) {
                            const auto &g = *reinterpret_cast<const Table<80> *>(tbl);
                            wse::gather(args, g.group, g.buffers, static_cast<uint32_t>(rows * out_bytes));
                        } else {
                            const auto &g = *reinterpret_cast<const Table<40> *>(tbl);
                            wse::gather(args, g.group, g.buffers, static_cast<uint32_t>(rows * out_bytes));
                        }
                    }
                    pipe_sync();
                    phase.sync();
                    if (hdr.g_is_root[i] && rows && !pe) {
                        const unsigned cols = hdr.g_columns[i];
                        const uint8_t *perm = at(GPermOff) + i * 80u;
                        const uint8_t *src_buf = at(g_dst_off);
                        uint8_t *dst_buf = output;
                        for (unsigned pos = 0; pos < cols; ++pos) {
                            const unsigned shard = perm[pos];
                            for (uint64_t row = 0; row < rows; ++row) {
                                peer::copy_bytes(
                                    dst_buf + (row * cols + shard) * out_bytes,
                                    src_buf + (pos * rows + row) * out_bytes, out_bytes
                                );
                            }
                        }
                    }
                }
                pipe_sync();
                phase.sync();
            }
            pipe_sync();
            wse::init_block_group(args).sync();
        };
        if (slot) {
            auto *q = dispatch;
            up::project_activate_quantize<Compensated>(
                reinterpret_cast<F8 *>(q), reinterpret_cast<E8 *>(q + capacity * 5120), weights,
                reinterpret_cast<E8 *>(weights + matrix), weights + matrix + scale,
                reinterpret_cast<E8 *>(weights + 2 * matrix + scale), reinterpret_cast<F8 *>(hidden),
                reinterpret_cast<E8 *>(hidden + capacity * (slot == 4 ? 64 : 96)), pe, slot, counts[slot - 1]
            );
        }
        pipe_sync();
        phase.sync();
        exchange_rows(false);
        down::Expert experts[4]{};
        for (unsigned i = 0; i < 4; ++i) {
            if (!layout.q[i]) continue;
            auto &e = experts[i];
            e.count = counts[i];
            const unsigned rows = *e.count;
            if (rows > capacity) __builtin_trap();
            if (keep) e.origins = reinterpret_cast<const down::Origin *>(e.count + 1);
            e.q = reinterpret_cast<F8 *>(at(layout.q[i]));
            e.s = reinterpret_cast<E8 *>(at(layout.s[i]));
            e.w = down_weights + (i % 3) * 78336;
            e.ws = reinterpret_cast<E8 *>(down_weights + (i % 3) * 78336 + (i == 3 ? 294912 : 73728));
            e.local = reinterpret_cast<BF *>(keep ? local + (i % 3) * 2048 : at(layout.local[i]));
            if (rows < capacity) {
                peer::zero_bytes(at(layout.q[i]) + rows * 2304, (capacity - rows) * 2304, pe);
                peer::zero_bytes(at(layout.s[i]) + rows * 72, (capacity - rows) * 72, pe);
            }
        }
        pipe_sync();
        phase.sync();
        down::project_entry(experts, pe, capacity);
        pipe_sync();
        phase.sync();
        exchange_rows(true);
        phase.sync();
        for (unsigned i = 0; i < 4; ++i) {
            if (b == 30 * i) {
                const unsigned rows = *counts[i];
                peer::zero_bytes(output + rows * 10240, (capacity - rows) * 10240, pe);
            }
        }
        if (keep) {
            if (experts[pe].local) {
                experts[pe].output = reinterpret_cast<BF *>(packed + (pe % 3) * 1024);
                down::pack_local(experts[pe], pe == 3 ? 128 : 64, capacity);
            }
            pipe_sync();
            phase.sync();
        }
    });
}

#include <pto/pto-inst.hpp>
#include <wse/pipe_sync.h>

namespace dsv41::combine {
using BF = __bf16;
constexpr unsigned width = 64, streams = 4, tile_width = 32;
using BFVec = pto::VecTileM32<BF, 1, tile_width>;
using Vec = pto::VecTileM32<float, 1, tile_width>;
using BFMem = pto::global_tensor<BF, pto::RowMajor<1, tile_width>>;

__attribute__((always_inline)) inline void load_bf16(Vec &values, BF *source) {
    BFVec bits;
    BFMem memory(source);
    pto::TLOAD(bits, memory);
    pto::TCVT(values, bits);
}

__attribute__((always_inline)) inline void round_bf16(Vec &values) {
    BFVec rounded;
    pto::TCVT(rounded, values);
    pto::TCVT(values, rounded);
}

__attribute__((always_inline)) inline void
finish_half(Vec &routed, Vec &moe, BF *post_z, const float *coeff, BF *output) {
    // Decode EP produces BF16 routed output before the model adds shared in BF16.
    round_bf16(routed);
    pto::TADD(moe, routed, moe);
    round_bf16(moe);

    // The four output streams use the same input tiles and distinct coefficients.
    Vec z0, z1, z2, z3;
    load_bf16(z0, post_z);
    load_bf16(z1, post_z + width);
    load_bf16(z2, post_z + 2 * width);
    load_bf16(z3, post_z + 3 * width);
    if (post_z == output) pipe_sync();
    for (unsigned out = 0; out < streams; ++out) {
        Vec contribution, coefficient;
        pto::TMULS(contribution, moe, coeff[4 + out]);
        pto::TEXPANDS(coefficient, coeff[8 + out]);
        pto::TFMA(contribution, z0, coefficient, contribution);
        pto::TEXPANDS(coefficient, coeff[12 + out]);
        pto::TFMA(contribution, z1, coefficient, contribution);
        pto::TEXPANDS(coefficient, coeff[16 + out]);
        pto::TFMA(contribution, z2, coefficient, contribution);
        pto::TEXPANDS(coefficient, coeff[20 + out]);
        pto::TFMA(contribution, z3, coefficient, contribution);
        BFVec result;
        pto::TCVT(result, contribution);
        BFMem dest(output + out * width);
        pto::TSTORE(dest, result);
    }
}

}  // namespace dsv41::combine
