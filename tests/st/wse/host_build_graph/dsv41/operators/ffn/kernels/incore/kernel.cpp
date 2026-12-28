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
#include "expert_mx.h"
#include "../../../../common/exchange/rows.h"
#include "../../../../common/linx_core_context.h"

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
    if (e.origins && rows < capacity) {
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

// EP2 Gate already places both origins in order. Validate before publishing the Down view.
static void pack_local(const Expert &e, unsigned width, unsigned capacity, bool ep2) {
    constexpr unsigned tokens = 8;
    const auto count = *e.count;
    if (count > capacity || (ep2 && count != 2 * tokens)) __builtin_trap();
    unsigned seen = 0;
    for (unsigned row = 0; row < count; ++row) {
        const auto origin = e.origins[row];
        if (!ep2 && origin.rank != 0) continue;
        if (origin.rank > 1 || origin.token >= tokens) __builtin_trap();
        const unsigned index = origin.rank * tokens + origin.token;
        if (ep2 && index != row) __builtin_trap();
        if (seen & (1u << index)) __builtin_trap();
        seen |= 1u << index;
        if (!ep2) peer::copy_bytes(e.output + index * width, e.local + row * width, width * sizeof(BF));
    }
    if (seen != (1u << (ep2 ? 2 * tokens : tokens)) - 1) __builtin_trap();
}

static void publish_rows(const Expert &e, unsigned pe, unsigned capacity, unsigned width, const peer::Endpoint *table) {
    const unsigned rows = *e.count;
    exchange::gather_rows(
        pe, rows, 5120 / width, exchange::UniformColumns{width * 2},
        [&](unsigned i, uint64_t) {
            return reinterpret_cast<const uint8_t *>(table[i].sram);
        },
        reinterpret_cast<uint8_t *>(e.output)
    );
    if (rows + pe < capacity) {
        using ZeroTile = VecTileM16<BF, 16, 16>;
        ZeroTile zero;
        TEXPANDS(zero, static_cast<BF>(0.f));
        for (unsigned r = rows + pe; r < capacity; r += 4) {
            for (unsigned column = 0; column < 5120; column += ZeroTile::Rows * ZeroTile::Cols) {
                global_tensor<BF, RowMajor<ZeroTile::Rows, ZeroTile::Cols>> dst(e.output + r * 5120 + column);
                TSTORE(dst, zero);
            }
        }
    }
}
}  // namespace down

#include "../orchestration/layout.h"

template <bool Compensated>
void ffn_entry(int64_t *args) {
    const auto &frame = *reinterpret_cast<const Tensor *>(args[0]);
    auto *a = reinterpret_cast<uint8_t *>(frame.buffer.addr + frame.start_offset);
    const auto &layout = *reinterpret_cast<const dsv41::ffn::Layout *>(a);
    const unsigned capacity = args[1], slot = args[3] >> 8, pe = get_pe_id();
    using namespace expert120;
    auto table = [&](unsigned offset) {
        return reinterpret_cast<const peer::Endpoint *>(a + offset);
    };
    operator_linx::invoke(args, [&] {
        auto phase = wse::init_group(args, args[4]);
        pipe_sync();
        phase.sync();
        uint8_t *inputs[4]{};
        const uint64_t *counts[4]{};
        const bool ep2 = args[2] & 2;
        for (unsigned i = 0; i < 4; ++i) {
            const auto &d = layout.slots[i];
            if (!d.local && slot != i + 1) continue;
            auto *input = a + d.input;
            if (d.source) {
                const auto &source = *table(d.source);
                auto *src = reinterpret_cast<uint8_t *>(source.sram);
                if (!d.input) input = src;
                else {
                    const bool origins = d.packed || (ep2 && d.local);
                    const unsigned length = (slot == i + 1 ? capacity * 5280 : 0) + 8 + (origins ? capacity * 8 : 0);
                    exchange::gather_input(pe, source, input, length);
                }
            }
            inputs[i] = input;
            counts[i] = reinterpret_cast<const uint64_t *>(input + (slot == i + 1 ? capacity * 5280 : 0));
        }
        pipe_sync();
        wse::init_block_group(args).sync();
        if (slot) {
            auto *q = inputs[slot - 1];
            up::project_activate_quantize<Compensated>(
                reinterpret_cast<F8 *>(q), reinterpret_cast<E8 *>(q + capacity * 5120), a + layout.gate_w,
                reinterpret_cast<E8 *>(a + layout.gate_s), a + layout.up_w, reinterpret_cast<E8 *>(a + layout.up_s),
                reinterpret_cast<F8 *>(a + layout.hidden),
                reinterpret_cast<E8 *>(a + layout.hidden + capacity * (slot == 4 ? 64 : 96)), pe, slot, counts[slot - 1]
            );
        }
        pipe_sync();
        phase.sync();
        down::Expert experts[4]{};
        for (unsigned i = 0; i < 4; ++i) {
            const auto &d = layout.slots[i];
            if (!d.local) continue;
            auto &e = experts[i];
            e.count = counts[i];
            const unsigned rows = *e.count, width = i == 3 ? 64 : 96;
            if (rows > capacity) __builtin_trap();
            if (d.packed || ep2) e.origins = reinterpret_cast<const down::Origin *>(e.count + 1);
            e.q = reinterpret_cast<F8 *>(a + d.q);
            e.s = reinterpret_cast<E8 *>(a + d.s);
            e.w = a + d.w;
            e.ws = reinterpret_cast<E8 *>(a + d.ws);
            e.local = reinterpret_cast<BF *>(a + d.local);
            const auto *peers = table(d.hidden_peers);
            auto gather = [&](unsigned offset, unsigned bytes, uint8_t *dst) {
                exchange::gather_rows(
                    pe, rows, 2304 / width, exchange::UniformColumns{bytes},
                    [&](unsigned r, uint64_t) {
                        return reinterpret_cast<const uint8_t *>(peers[r].sram) + offset;
                    },
                    dst
                );
            };
            gather(0, width, a + d.q);
            gather(capacity * width, width / 32, a + d.s);
            if (d.source && i != 3) {
                peer::zero_bytes(e.q + rows * 2304, (capacity - rows) * 2304, pe);
                peer::zero_bytes(e.s + rows * 72, (capacity - rows) * 72, pe);
            }
        }
        pipe_sync();
        phase.sync();
        down::project_entry(experts, pe, capacity);
        pipe_sync();
        phase.sync();
        for (unsigned i = 0; i < 4; ++i) {
            const auto &d = layout.slots[i];
            if (!d.output) continue;
            experts[i].output = reinterpret_cast<BF *>(a + d.output);
            down::publish_rows(
                experts[i], pe, d.source && i != 3 ? capacity : 0, i == 3 ? 128 : 64, table(d.published)
            );
        }
        pipe_sync();
        phase.sync();
        if (args[2]) {
            if (experts[pe].local) {
                const bool ordered = pe < 3 && ep2;
                if (!ordered) experts[pe].output = reinterpret_cast<BF *>(a + layout.slots[pe].packed);
                down::pack_local(experts[pe], pe == 3 ? 128 : 64, capacity, ordered);
            }
            pipe_sync();
            phase.sync();
        }
    });
}
