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
#include "host/raii_scope_guard.h"
#include "platform/sim/sim_context/cpu_sim_context.h"
#include <wse/collective.h>
#include "intrinsic.h"
#include <wse/group.h>
#include <wse/pipe_sync.h>
#include <wse/sa.h>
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
// arithmetic and the reciprocal broadcast both require.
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

// Compute W^T X^T. The four 32-channel groups occupy the four M banks of
// one 128x8 result. A column-major store restores the token-major layout.
using F8 = __fp8_e4m3;
using E8 = __fp8_e8m0;
using Weight = SharedTile<SharedMatrixLeft<F8, 128, 128>>;
using WeightScale = SharedTile<SharedMatrixLeft<E8, 128, 4>>;
using Activation = SharedTile<SharedMatrixRight<F8, 8, 128>>;
using ActivationScale = SharedTile<SharedMatrixRight<E8, 8, 4>>;
using WideAcc = Tile<Location::Acc, float, 128, 8>;

static void wo_b_block(F8 *wb, E8 *sb, float *partial, unsigned col, Activation &x, ActivationScale &xs) {
    Weight w;
    WeightScale ws;
    WideAcc acc;
    global_tensor<F8, RowMajor<128, 128, 5120>> mw(wb + col);
    global_tensor<E8, RowMajor<128, 4>> mws(sb + 4 * col);
    TLOAD(w, mw);
    TLOAD(ws, mws);
    TMATMUL_MX<FixpAttr{}.transpose_a()>(acc, w, ws, x, xs);
    global_tensor<float, ColMajor<128, 8, 5120>> out(partial + col);
    TSTORE(out, acc);
}

template <bool Compensated>
static void wo_a_panel(F8 *codes, E8 *scales, F8 *wa, E8 *sa, __bf16 *output) {
    constexpr unsigned K = 4096, Panels = K / 128;
    WideAcc accumulators[2], correction;
    for (unsigned panel = 0; panel < Panels; ++panel) {
        Activation x;
        ActivationScale xs;
        Weight w;
        WeightScale ws;
        global_tensor<F8, RowMajor<8, 128, K>> mx(codes + panel * 128);
        global_tensor<E8, RowMajor<8, 4, K / 32>> ms(scales + panel * 4);
        global_tensor<F8, RowMajor<128, 128>> mw(wa + panel * 128 * 128);
        global_tensor<E8, RowMajor<128, 4, K / 32>> mws(sa + panel * 4);
        TLOAD(x, mx);
        TLOAD(xs, ms);
        TLOAD(w, mw);
        TLOAD(ws, mws);
        auto &result = accumulators[panel % 2];
        auto &previous = accumulators[1 - panel % 2];
        if (panel == 0) {
            TMATMUL_MX<FixpAttr{}.transpose_a()>(result, w, ws, x, xs);
            if constexpr (Compensated) TEXPANDS(correction, 0.0f);
        } else if constexpr (!Compensated) {
            TMATMUL_MX_ACC<FixpAttr::keep_acc().transpose_a()>(result, previous, w, ws, x, xs);
        } else {
            // TwoSum retains the low bits of each K128 addition until the final BF16 round.
            WideAcc product, panel_hi, sum_hi, sum_lo, panel_lo, error;
            TMATMUL_MX<FixpAttr{}.transpose_a()>(product, w, ws, x, xs);
            TADD(result, previous, product);
            TSUB(panel_hi, result, previous);
            TSUB(sum_hi, result, panel_hi);
            TSUB(sum_lo, previous, sum_hi);
            TSUB(panel_lo, product, panel_hi);
            TADD(error, sum_lo, panel_lo);
            TADD(correction, correction, error);
        }
    }
    auto &result = accumulators[(Panels - 1) % 2];
    Tile<Location::Vec, __bf16, 128, 8> rounded;
    if constexpr (Compensated) {
        WideAcc total;
        TADD(total, result, correction);
        TCVT<LINX_RNE>(rounded, total);
    } else {
        TCVT<LINX_RNE>(rounded, result);
    }
    global_tensor<__bf16, ColMajor<128, 8>> dst(output);
    TSTORE(dst, rounded);
}

template <bool Compensated>
static void project(F8 *codes, E8 *scales, F8 *wa, E8 *sa, F8 *wb, E8 *sb, float *partial) {
    // Right STREGs require TLOAD. The partial area is private until WO-B
    // finishes, so its prefix can hold the BF16 rows and the four MX32 groups.
    auto *rows = reinterpret_cast<__bf16 *>(partial);
    auto *quantized = reinterpret_cast<F8 *>(rows + 8 * 128);
    auto *exponents = reinterpret_cast<E8 *>(quantized + 8 * 128);
    wo_a_panel<Compensated>(codes, scales, wa, sa, rows);
    pipe_sync();
    for (unsigned group = 0; group < 4; ++group) {
        Rounded rounded;
        Clipped clipped;
        Col32<float> code;
        global_tensor<__bf16, RowMajor<8, 32, 128>> src(rows + 32 * group);
        TLOAD(rounded, src);
        quantize_tile(rounded, clipped, code);
        CubeTileM32<F8, 8, 32> values;
        CubeTileM32<E8, 8, 4, 8, 1> scale;
        TCVT(values, clipped);
        TCVT(scale, code);
        global_tensor<F8, RowMajor<8, 32, 128>> dst(quantized + 32 * group);
        global_tensor<E8, RowMajor<8, 1, 4>> exponent(exponents + group);
        TSTORE(dst, values);
        TSTORE(exponent, scale);
    }
    pipe_sync();
    Activation x;
    ActivationScale xs;
    global_tensor<F8, RowMajor<8, 128>> mx(quantized);
    global_tensor<E8, RowMajor<8, 4>> ms(exponents);
    TLOAD(x, mx);
    TLOAD(xs, ms);
    // Both input tiles must be resident before the first partial overwrites the prefix.
    pipe_sync();
    for (unsigned col = 0; col < 5120; col += 128)
        wo_b_block(wb, sb, partial, col, x, xs);
}

static uint8_t *bytes(int64_t arg) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(arg);
    return reinterpret_cast<uint8_t *>(tensor.buffer.addr) + tensor.start_offset * get_element_size(tensor.dtype);
}

static void exchange_rows(const int64_t *args, unsigned projection, uint8_t *ws) {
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

static void reduce_rows(const int64_t *args, unsigned projection, uint8_t *ws) {
    for (unsigned half = 0; half < 64; half += 32) {
        using Sum = pto::VecTileM32<float, 32, 32, 8, 32>;
        using Memory = pto::global_tensor<float, pto::RowMajor<8, 64>>;
        auto rows = [&](unsigned r) {
            auto *base = projection < 64 ? ws + layout::Rows + r * 2048 : bytes(args[3 + r / 16]) + (r % 16) * 2048;
            return reinterpret_cast<float *>(base) + half;
        };
        Sum total;
        Memory first(rows(0));
        pto::TLOAD(total, first);
        for (unsigned r = 1; r < 64; ++r) {
            Sum next;
            Memory value(rows(r));
            pto::TLOAD(next, value);
            pto::TADD(total, total, next);
        }
        pto::VecTileM32<__bf16, 32, 32, 8, 32> rounded;
        pto::TCVT(rounded, total);
        pto::global_tensor<__bf16, pto::RowMajor<8, 64>> target(reinterpret_cast<__bf16 *>(bytes(args[7])) + half);
        pto::TSTORE(target, rounded);
    }
}

// The two SA counters count one-byte commands, independently of the DMA
// payload counters. Each acknowledgement precedes reuse of both command bytes.
struct Handoff {
    wse::SaHandle sa;
    uint8_t *request;
    uint8_t *done;

    void publish(uint8_t *key, uint8_t phase) const {
        *key = phase;
        pipe_sync();
        sa.publish(reinterpret_cast<uintptr_t>(key), 1);
    }

    void wait(const uint8_t *key, uint8_t phase, unsigned event) const {
        sa.subscribe(reinterpret_cast<uintptr_t>(key), phase, event);
        sa.wait(event);
        if (*key != phase) throw std::logic_error("WO SA phase mismatch");
    }
};
}  // namespace

template <bool Compensated>
static void wo_entry(int64_t *args) {
    const unsigned owner = args[8], projection = args[9], id = args[10];
    const bool sender_only = owner == 80;
    const auto *invocation = wse::invocation();
    if (!invocation) throw std::logic_error("WO requires a WSE invocation");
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

    namespace cpu = pto::linx_cpu;
    const cpu::BlockConfig config{.blockId = uint64_t(get_block_idx(args)), .coreId = unsigned(get_core_id(args))};
    cpu::BlockEntries entries{};
    auto check_slot = [&](unsigned slot) {
        if (pto::get_thread_idx() != slot || cpu::nativeBankWidth() != (slot == 0 ? 4u : 1u) ||
            (!sender_only && cpu::blockId() != owner) || cpu::coreId() != local_core)
            throw std::logic_error("unexpected WO SMT entry");
    };
    if (sender_only) {
        entries[1] = [&] {
            check_slot(1);
            push_in_sends();
        };
        cpu::runBlock(entries, config);
        return;
    }

    auto *arena = bytes(args[0]);
    const auto size = projection < 64 ? reinterpret_cast<const Tensor *>(args[0])->nbytes() - layout::Workspace : 0;
    auto *ws = arena + size;
    // InputPlan[0,8) holds DMA counters and [16,40) the input plan.
    const Handoff handoff{wse::bind_sa(args), ws + layout::InputPlan + 48, ws + layout::InputPlan + 56};
    const uint8_t rows_phase = has_exchange ? 2 : 1;
    entries[0] = [&] {
        check_slot(0);
        handoff.sa.init(reinterpret_cast<uintptr_t>(handoff.request));
        handoff.sa.init(reinterpret_cast<uintptr_t>(handoff.done));
        cpu::syncCore();
        auto barrier = wse::init_group(args, id);
        if (has_exchange) {
            pipe_sync();
            barrier.sync();
            handoff.publish(handoff.request, 1);
            handoff.wait(handoff.done, 1, 1);
            barrier.sync();
        }
        const bool transfer = size > layout::PartialBytes;
        if (projection < 64) {
            project<Compensated>(
                reinterpret_cast<__fp8_e4m3 *>(transfer ? arena + layout::PartialBytes : bytes(args[1])),
                reinterpret_cast<__fp8_e8m0 *>(transfer ? arena + layout::PartialBytes + 32768 : bytes(args[2])),
                reinterpret_cast<__fp8_e4m3 *>(bytes(args[3])), reinterpret_cast<__fp8_e8m0 *>(bytes(args[4])),
                reinterpret_cast<__fp8_e4m3 *>(bytes(args[5])), reinterpret_cast<__fp8_e8m0 *>(bytes(args[6])),
                reinterpret_cast<float *>(arena)
            );
        }

        pipe_sync();
        barrier.sync();
        handoff.publish(handoff.request, rows_phase);
        handoff.wait(handoff.done, rows_phase, 1);
        reduce_rows(args, projection, ws);
        pipe_sync();
        barrier.sync();
    };
    // CPUSIM creates a host thread for T1. Carry the issuing Core's DMA
    // identity and region map into it, with independent SRAM read checks.
    entries[1] = [&, issuer = *invocation]() mutable {
        auto *previous = wse::invocation();
        if (sim_context_bind_invocation_context(&issuer) != 0)
            throw std::runtime_error("WO failed to bind the SMT1 DMA issuer");
        auto restore = RAIIScopeGuard([previous] {
            if (sim_context_bind_invocation_context(previous) != 0) std::terminate();
        });
        check_slot(1);
        cpu::syncCore();
        if (has_exchange) {
            handoff.wait(handoff.request, 1, 0);
            push_in_sends();
            const auto *meta = reinterpret_cast<const uint32_t *>(ws + layout::InputPlan + 16);
            if (meta[0]) {
                wse::CollectiveGroup<2> pair{1u, {{{device, meta[2]}, {device, meta[5]}}}};
                wse::alltoallv(args, pair, nullptr, 0u, {meta[4], meta[0]});
            }
            handoff.publish(handoff.done, 1);
        }
        handoff.wait(handoff.request, rows_phase, 0);
        exchange_rows(args, projection, ws);
        handoff.publish(handoff.done, rows_phase);
    };
    cpu::runBlock(entries, config);
}
