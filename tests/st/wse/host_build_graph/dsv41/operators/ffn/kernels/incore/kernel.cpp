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
    } else {
#ifdef DSV41_FFN_RECIPES_BF16
        TMATMUL_MX_ACC(output.value, previous.value, x, xs, w, ws, fixp::Options<FixpAttr::keep_acc()>{});
#else
        // FP32 SwiGLU consumes a rounded K128 panel sum. LINX CPU's accumulating
        // instruction instead seeds the first FMA with the previous panel.
        TMATMUL_MX(output.value, x, xs, w, ws);
        TADD(output.value, output.value, previous.value);
#endif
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
#ifdef DSV41_FFN_RECIPES_BF16
    // Match Recipes by rounding Gate/Up FP32 accumulators to BF16 with ties to even
    // before SwiGLU, then converting back to FP32 and continuing computation in the accumulator tiles.
    CubeAccumulatorM32<BF, 8, 32> gate_bf, up_bf;
    TCVT<LINX_RNE>(gate_bf, gate);
    TCVT<LINX_RNE>(up_bf, up);
    TCVT(gate, gate_bf);
    TCVT(up, up_bf);
#endif
    TMINS(gc, gate, 10.f);
    TMAXS(ul, up, -10.f);
    TMINS(uc, ul, 10.f);
    TNEG(neg, gc);
    TEXP(exponent, neg);
    TADDS(denominator, exponent, 1.f);
    TDIV(silu, gc, denominator);
    TMUL(hidden, silu, uc);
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

template <class W, unsigned Width, bool Compensated, unsigned P = 0>
__attribute__((always_inline)) static inline void gate_up_pair(
    F8 *input_q, E8 *input_s, uint8_t *gate_w, E8 *gate_s, uint8_t *up_w, E8 *up_s, F8 *hq, E8 *hs, unsigned row,
    unsigned column, Projection<Compensated> &previous_gate, Projection<Compensated> &previous_up
) {
    constexpr unsigned pack = std::is_same_v<W, F4> ? 2 : 1;
    CubeTileM32<F8, 8, 128> x;
    CubeTileM32<E8, 8, 4> xs;
    CubeTileN8<W, 128, 32> w;
    CubeTileM32<E8, 32, 4> ws;
    Projection<Compensated> gate, up;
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
    if constexpr (P + 1 < 40)
        gate_up_pair<W, Width, Compensated, P + 1>(
            input_q, input_s, gate_w, gate_s, up_w, up_s, hq, hs, row, column, gate, up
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
        Projection<Compensated> gate, up;
        gate_up_pair<W, Width, Compensated>(
            input_q, input_s, gate_w, gate_s, up_w, up_s, hq, hs, row, column, gate, up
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
    const peer::Group *gather_group;
    unsigned lane;
    const uint64_t *count;
    F8 *q;
    E8 *s;
    uint8_t *w;
    E8 *ws;
    BF *local;
    BF *output;
    const uint32_t *prefix;
    const peer::Group *publish_group;
    const uint32_t *qp;
    const uint32_t *sp;
};
static void gather_hidden(const Expert *experts, unsigned pe, const uint8_t *hq, const uint8_t *hs) {
    for (unsigned slot = 0; slot < 4; ++slot) {
        const auto &e = experts[slot];
        if (!e.gather_group) continue;
        const auto &lane = *e.gather_group;
        // Producer-only members still enter both collective barriers.
        const unsigned rows = e.local ? *e.count : 0;
        exchange::gather_rows(lane, pe, rows, e.qp, hq, reinterpret_cast<uint8_t *>(e.q), -1);
        exchange::gather_rows(lane, pe, rows, e.sp, hs, reinterpret_cast<uint8_t *>(e.s), -1);
    }
}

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

static void publish_rows(const Expert *experts, unsigned pe, unsigned capacity) {
    for (unsigned slot = 0; slot < 4; ++slot) {
        const auto &e = experts[slot];
        if (!e.publish_group) continue;
        const unsigned rows = *e.count;
        const auto &lane = *e.publish_group;
        exchange::gather_rows(
            lane, pe, rows, e.prefix, reinterpret_cast<uint8_t *>(e.local), reinterpret_cast<uint8_t *>(e.output), 0
        );
        if (e.lane == 0 && rows + pe < capacity) {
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
}
}  // namespace down

namespace {
static void phase_sync(const wse::Group &barrier, uint64_t *counter, unsigned pe) {
    barrier.sync();
    ++counter[pe];
}
template <class T>
T *pointer(int64_t argument) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(argument);
    return reinterpret_cast<T *>(tensor.buffer.addr + tensor.start_offset);
}
}  // namespace
template <bool Compensated>
void ffn_entry(int64_t *args) {
    auto *arena = pointer<uint8_t>(args[0]);
    const auto *offset = pointer<uint64_t>(args[1]);
    const auto *endpoints = pointer<peer::Endpoint>(args[2]);
    auto *observations = pointer<peer::RouteObservation>(args[3]);
    const unsigned entry = args[5], device = args[6], selected = args[7], capacity = args[8], pe = get_pe_id();
    operator_linx::invoke(args, [&] {
        if (entry == 144) {
            auto barrier = wse::init_group(args, pe);
            auto *counter = reinterpret_cast<uint64_t *>(arena + offset[71]);
            phase_sync(barrier, counter, pe);
            return;
        }
        if (entry == 44) {
            up::project_activate_quantize<Compensated>(
                reinterpret_cast<expert120::F8 *>(arena + offset[0]),
                reinterpret_cast<expert120::E8 *>(arena + offset[1]), arena + offset[2],
                reinterpret_cast<expert120::E8 *>(arena + offset[3]), arena + offset[4],
                reinterpret_cast<expert120::E8 *>(arena + offset[5]),
                reinterpret_cast<expert120::F8 *>(arena + offset[6]),
                reinterpret_cast<expert120::E8 *>(arena + offset[7]), pe, offset[9],
                reinterpret_cast<const uint64_t *>(arena + offset[8])
            );
            return;
        }
        down::Expert experts[4]{};
        bool pack_for_combine = false;
        for (unsigned slot = 0; slot < 4; ++slot) {
            const auto *record = offset + 10 + 10 * slot;
            if (offset[72 + slot]) {
                experts[slot].origins = reinterpret_cast<const down::Origin *>(arena + offset[72 + slot]);
                pack_for_combine = true;
            }
            experts[slot].count = reinterpret_cast<const uint64_t *>(arena + record[0]);
            experts[slot].q = reinterpret_cast<expert120::F8 *>(arena + record[1]);
            experts[slot].s = reinterpret_cast<expert120::E8 *>(arena + record[2]);
            experts[slot].w = arena + record[3];
            experts[slot].ws = reinterpret_cast<expert120::E8 *>(arena + record[4]);
            experts[slot].local = record[5] ? reinterpret_cast<expert120::BF *>(arena + record[5]) : nullptr;
            experts[slot].output = record[6] ? reinterpret_cast<expert120::BF *>(arena + record[6]) : nullptr;
            experts[slot].lane = record[7];
            experts[slot].prefix = reinterpret_cast<const uint32_t *>(arena + record[8]);
            experts[slot].qp = reinterpret_cast<const uint32_t *>(arena + record[9]);
            experts[slot].sp = reinterpret_cast<const uint32_t *>(arena + offset[59 + slot]);
        }
        if (entry == 47) {
            down::project_entry(experts, pe, capacity);
            if (pack_for_combine) {
                wse::init_block_group(args).sync();
                if (experts[pe].origins) down::pack_local(experts[pe], pe == 3 ? 128 : 64, capacity);
            }
        } else if (entry == 46 || entry == 48) {
            auto barrier = wse::init_group(args, pe);
            const auto *record = offset + 10 + 10 * selected;
            auto *reference = entry == 46 ? arena + offset[6] : reinterpret_cast<uint8_t *>(experts[selected].local);
            const auto extent =
                entry == 46 ? offset[7] + 3 * capacity - offset[6] : uint64_t(capacity) * (selected == 3 ? 256 : 128);
            const unsigned rank = offset[(entry == 46 ? 51 : 55) + selected],
                           members = offset[(entry == 46 ? 63 : 67) + selected];
            auto lane = peer::mixed_group(reference, extent, rank, members, endpoints, device, &barrier);
            lane.observations = observations + uint64_t(pe) * members;
            if (entry == 46) {
                experts[selected].gather_group = &lane;
                down::gather_hidden(experts, pe, arena + offset[6], arena + offset[7]);
            } else {
                experts[selected].publish_group = &lane;
                down::publish_rows(experts, pe, capacity);
            }
        } else __builtin_trap();
    });
}
