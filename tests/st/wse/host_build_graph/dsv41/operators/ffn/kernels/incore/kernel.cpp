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
#include <wse/collective.h>
#include <wse/pipe_sync.h>
#include "../../../../common/peer.h"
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

}  // namespace down

#include "../orchestration/layout.h"

template <bool Compensated>
void ffn_entry(int64_t *args) {
    const unsigned capacity = args[2], pe = get_pe_id();
    if (!capacity) {
        if (!pe) {
            const uint64_t meta = static_cast<uint64_t>(args[3]);
            const uint32_t device = static_cast<uint32_t>(meta & 0xffu);
            const uint32_t src_core = static_cast<uint32_t>((meta >> 8) & 0xffu);
            const uint32_t count = static_cast<uint32_t>((meta >> 16) & 0xffu);
            for (uint32_t i = 0; i < count; ++i) {
                const uint64_t s0 = static_cast<uint64_t>(args[4 + 2 * i]);
                const uint64_t s1 = static_cast<uint64_t>(args[5 + 2 * i]);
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
    const auto &frame = *reinterpret_cast<const Tensor *>(args[0]);
    auto *a = reinterpret_cast<uint8_t *>(frame.buffer.addr + frame.start_offset);
    const auto &layout = *reinterpret_cast<const dsv41::ffn::Layout *>(a);
    const unsigned slot = args[4] >> 8;
    using namespace expert120;
    operator_linx::invoke(args, [&] {
        auto phase = wse::init_group(args, args[5]);
        pipe_sync();
        phase.sync();
        auto *workspace = a + layout.workspace;
        const auto *inputs = reinterpret_cast<const uint64_t *>(workspace + 16);
        const auto &ext = *reinterpret_cast<const dsv41::ffn::ExtDispatchTable *>(workspace + dsv41::ffn::ExtRecvOff);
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
        if (!pe) run_a2a(workspace + 64, 0, 0);
        pipe_sync();
        phase.sync();
        const uint64_t *counts[4]{};
        const bool ep2 = args[3] & 2;
        for (unsigned i = 0; i < 4; ++i) {
            const auto &d = layout.slots[i];
            if (!d.local && slot != i + 1) continue;
            counts[i] = reinterpret_cast<const uint64_t *>(inputs[i] + (slot == i + 1 ? capacity * 5280 : 0));
            if (*counts[i] > capacity) __builtin_trap();
        }
        auto exchange_rows = [&](bool down) {
            using namespace dsv41::ffn;
            const auto &hdr = *reinterpret_cast<const CommHeader *>(workspace + CommHeaderOff);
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
                        auto *h = a + layout.hidden;
                        for (uint64_t row = 0; row < rows; ++row) {
                            peer::copy_bytes(workspace + pack_off + row * stride, h + row * width, width);
                            peer::copy_bytes(
                                workspace + pack_off + row * stride + width, h + capacity * width + row * scale_w,
                                scale_w
                            );
                        }
                        pipe_sync();
                    }
                    if (hdr.ag_n[i] && rows && !pe) {
                        const uint8_t *tbl = workspace + AgTblOff;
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
                        const uint8_t *tbl = workspace + BcTblBaseOff + i * BcTblStride;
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
                    const auto &d = layout.slots[i];
                    if (d.local && rows && !pe) {
                        const uint32_t up_n = (i == 3) ? 36u : 24u;
                        const uint32_t s_pack = (i == 3) ? SharedPackStride : RoutedPackStride;
                        const uint8_t *src_buf = workspace + (hdr.bc_is_root[i] ? ag_dst_off : bc_dst_off);
                        for (uint64_t row = 0; row < rows; ++row) {
                            for (unsigned u = 0; u < up_n; ++u) {
                                const uint8_t *p = src_buf + (u * rows + row) * s_pack;
                                peer::copy_bytes(a + d.q + row * 2304u + u * width, p, width);
                                peer::copy_bytes(a + d.s + row * 72u + u * scale_w, p + width, scale_w);
                            }
                        }
                    }
                } else {
                    const uint32_t out_bytes = hdr.g_out_bytes[i];
                    if (hdr.g_n[i] && rows && !pe) {
                        const uint8_t *tbl = workspace + GTblBaseOff + i * GTblStride;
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
                        const uint8_t *perm = workspace + GPermOff + i * 80u;
                        const uint8_t *src_buf = workspace + g_dst_off;
                        uint8_t *dst_buf = a + layout.slots[i].output;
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
            auto *q = reinterpret_cast<uint8_t *>(inputs[slot - 1]);
            up::project_activate_quantize<Compensated>(
                reinterpret_cast<F8 *>(q), reinterpret_cast<E8 *>(q + capacity * 5120), a + layout.gate_w,
                reinterpret_cast<E8 *>(a + layout.gate_s), a + layout.up_w, reinterpret_cast<E8 *>(a + layout.up_s),
                reinterpret_cast<F8 *>(a + layout.hidden),
                reinterpret_cast<E8 *>(a + layout.hidden + capacity * (slot == 4 ? 64 : 96)), pe, slot, counts[slot - 1]
            );
        }
        pipe_sync();
        phase.sync();
        exchange_rows(false);
        down::Expert experts[4]{};
        for (unsigned i = 0; i < 4; ++i) {
            const auto &d = layout.slots[i];
            if (!d.local) continue;
            auto &e = experts[i];
            e.count = counts[i];
            const unsigned rows = *e.count;
            if (rows > capacity) __builtin_trap();
            if (d.packed || ep2) e.origins = reinterpret_cast<const down::Origin *>(e.count + 1);
            e.q = reinterpret_cast<F8 *>(a + d.q);
            e.s = reinterpret_cast<E8 *>(a + d.s);
            e.w = a + d.w;
            e.ws = reinterpret_cast<E8 *>(a + d.ws);
            e.local = reinterpret_cast<BF *>(a + d.local);
            if (rows < capacity) {
                peer::zero_bytes(a + d.q + rows * 2304, (capacity - rows) * 2304, pe);
                peer::zero_bytes(a + d.s + rows * 72, (capacity - rows) * 72, pe);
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
            const auto &d = layout.slots[i];
            if (d.output) {
                const unsigned rows = *counts[i];
                peer::zero_bytes(a + d.output + rows * 10240, (capacity - rows) * 10240, pe);
            }
        }
        if (args[3]) {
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
