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
#include "tensor.h"
#include "intrinsic.h"
#include "wse/dma.h"
#include "wse/urma.h"
#include "sram_args.h"
#include "../orchestration/layout.h"
#include "../../../../common/exchange/indexed_rows.h"
#include "../../../../common/linx_core_context.h"

using namespace pto;

namespace {
using BF = __bf16;
constexpr unsigned tokens = 8, local_experts = 3, top_k = 6, width = 64, streams = 4, tile_width = 32;
using BFVec = VecTileM32<BF, 1, tile_width>;
using Vec = VecTileM32<float, 1, tile_width>;
using BFMem = global_tensor<BF, RowMajor<1, tile_width>>;

struct Selection {
    int32_t ids[top_k];
    float weights[top_k];
};
static_assert(sizeof(Selection) == 48);

__attribute__((always_inline)) inline void load_bf16(Vec &values, BF *source) {
    BFVec bits;
    BFMem memory(source);
    TLOAD(bits, memory);
    TCVT(values, bits);
}

__attribute__((always_inline)) inline void round_bf16(Vec &values) {
    BFVec rounded;
    TCVT(rounded, values);
    TCVT(values, rounded);
}

__attribute__((always_inline)) inline void
finish_half(Vec &routed, Vec &moe, BF *post_z, const float *coeff, BF *output) {
    // Decode EP produces BF16 routed output before the model adds shared in BF16.
    round_bf16(routed);
    TADD(moe, routed, moe);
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
        TMULS(contribution, moe, coeff[4 + out]);
        TEXPANDS(coefficient, coeff[8 + out]);
        TFMA(contribution, z0, coefficient, contribution);
        TEXPANDS(coefficient, coeff[12 + out]);
        TFMA(contribution, z1, coefficient, contribution);
        TEXPANDS(coefficient, coeff[16 + out]);
        TFMA(contribution, z2, coefficient, contribution);
        TEXPANDS(coefficient, coeff[20 + out]);
        TFMA(contribution, z3, coefficient, contribution);
        BFVec result;
        TCVT(result, contribution);
        BFMem dest(output + out * width);
        TSTORE(dest, result);
    }
}

struct Receiver {
    unsigned device, core;

    bool local(const peer::Endpoint &ep) const { return ep.device_id == device && ep.core_id == core; }

    template <typename T>
    T *row(const peer::Endpoint &ep, unsigned index, unsigned count, uint8_t *landing) const {
        const unsigned bytes = count * sizeof(T);
        if (local(ep)) return reinterpret_cast<T *>(exchange::range(ep, uint64_t(index) * bytes, bytes));
        // The previous use of this PE's unpublished row drains before another indexed transfer.
        pipe_sync();
        exchange::read_indexed_row(ep, index, bytes, 1, landing);
        pipe_sync();
        return reinterpret_cast<T *>(landing);
    }
};

// Pull one 64-column slice per token. Local PTO loads are only for colocated shards.
void stage_rows(
    int64_t *args, Receiver self, const peer::Endpoint &down, unsigned offset, unsigned stride, uint64_t dst,
    unsigned pitch
) {
    constexpr unsigned bytes = width * sizeof(BF);
    auto *src = exchange::range(down, offset, (tokens - 1) * stride + bytes);
    if (self.local(down)) {
        for (unsigned t = 0; t < tokens; ++t)
            peer::copy_bytes(reinterpret_cast<uint8_t *>(dst + t * pitch), src + t * stride, bytes);
        pipe_sync();
    } else {
        const auto event = wse::dma_submit(args, {dst, reinterpret_cast<uint64_t>(src), tokens, bytes, stride, pitch});
        wse::dma_wait_source(args, event);
    }
}

// Both directions use the local Read window and the peer Write window,
// including zero-byte ACKs. Only PE0 owns URMA tickets for this physical Core.
void publish_and_wait(int64_t *args, Receiver self, unsigned rank, uint64_t control, bool consumed) {
    using namespace dsv41::ffn;
    const unsigned other = peer_device(control), id = window_id(rank);
    const wse::UrmaWindow src{self.device, self.core, id, 1}, dst{other, self.core, id + 1, 1};
    const wse::UrmaWindow local{self.device, self.core, id + 2, 1}, remote{other, self.core, id + 2, 1};
    const unsigned offset = consumed ? sizeof(uint32_t) : 0;
    const auto event = wse::urma_submit(
        args, {src, dst, 0, 0, consumed ? 0u : 1u, consumed ? 0u : ReturnBytes, 0, 0, remote, offset, epoch(control)}
    );
    wse::urma_wait(args, event);
    wse::urma_release(args, event);
    wse::urma_wait_notify(args, local, offset, epoch(control));
}

void combine_expert_residual(
    const dsv41::ffn::CombineSources &sources, const Receiver &receiver, BF *shared_rows, unsigned pe, uint8_t *frame,
    const peer::Endpoint &remote
) {
    using dsv41::ffn::OutputBytes;
    auto *pre_mix = reinterpret_cast<float *>(frame + dsv41::ffn::XBytes);
    auto *scratch = receiver.local(sources.coefficients) ? nullptr : frame + OutputBytes + pe * 24 * sizeof(float);
    for (unsigned token = pe; token < tokens; token += 4) {
        // The future x row is private to this PE. A routed row and its selection occupy disjoint intervals.
        auto *pending = frame + token * streams * width * sizeof(BF);
        auto *output = reinterpret_cast<BF *>(pending);
        Vec low, high;
        TEXPANDS(low, 0.0f);
        TEXPANDS(high, 0.0f);
        const auto &choice = *receiver.row<Selection>(sources.selection[token], 0, 1, pending + width * sizeof(BF));
        unsigned seen = 0;
        for (unsigned k = 0; k < top_k; ++k) {
            const auto expert = static_cast<unsigned>(choice.ids[k]);
            if (expert >= top_k || (seen & (1u << expert))) __builtin_trap();
            seen |= 1u << expert;

            BF *values;
            if (expert < local_experts) {
                values = receiver.row<BF>(sources.packed[expert], token, width, pending);
            } else {
                const auto row = token * (top_k - local_experts) + expert - local_experts;
                values = receiver.row<BF>(remote, row, width, pending);
            }
            Vec low_values, high_values;
            load_bf16(low_values, values);
            load_bf16(high_values, values + tile_width);
            const float weight = choice.weights[k];
            TMULS(low_values, low_values, weight);
            TMULS(high_values, high_values, weight);
            TADD(low, low, low_values);
            TADD(high, high, high_values);
        }

        auto *shared = shared_rows + token * width;
        Vec shared_low, shared_high;
        load_bf16(shared_low, shared);
        load_bf16(shared_high, shared + tile_width);
        auto *post_z = receiver.row<BF>(sources.post_z, token, streams * width, pending);
        const auto *coeff = receiver.row<float>(sources.coefficients, token, 24, scratch);
        VecTileM32<float, 1, streams> mix;
        global_tensor<const float, RowMajor<1, streams>> source(coeff);
        global_tensor<float, RowMajor<1, streams>> dest(pre_mix + token * streams);
        TLOAD(mix, source);
        TSTORE(dest, mix);

        finish_half(low, shared_low, post_z, coeff, output);
        finish_half(high, shared_high, post_z + tile_width, coeff, output + tile_width);
    }
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    using namespace dsv41::ffn;
    const uint64_t control = args[4];
    const unsigned round = epoch(control);
    const unsigned rank = args[3], device = uint64_t(args[3]) >> 32, core = get_core_id(args);
    const Receiver receiver{device, core};
    wse::SramView frame, workspace, table;
    if (rank >= 80 || !wse::make_sram_view(args, *reinterpret_cast<const Tensor *>(args[0]), frame, core) ||
        !wse::make_sram_view(args, *reinterpret_cast<const Tensor *>(args[1]), workspace, core) ||
        !wse::make_sram_view(args, *reinterpret_cast<const Tensor *>(args[2]), table, core) ||
        workspace.bytes != SharedScratch + (round ? ExchangeBytes : 0) || table.bytes != table_bytes(round != 0))
        __builtin_trap();
    const auto &sources = *reinterpret_cast<const dsv41::ffn::CombineSources *>(table.address);
    const auto scratch = receiver.local(sources.coefficients) ? 0 : dsv41::ffn::CoefficientScratch;
    if (frame.bytes != OutputBytes + scratch) __builtin_trap();
    operator_linx::invoke(args, [&] {
        auto group = wse::init_group(args, control & 7);
        auto *local = reinterpret_cast<uint8_t *>(frame.address);
        constexpr unsigned row_bytes = width * sizeof(BF);
        auto *landing = reinterpret_cast<uint8_t *>(workspace.address);
        const unsigned pe = get_pe_id();
        const auto &shared = sources.packed[local_experts];
        // K244 drains the packed Down writes and joins the full-die Group before returning.
        // TODO(sync issue #33): Subscribe to the source owner when producer-level readiness is available.
        // PE3 gathers the shared half-shard; PE0..2 interleave the peer returns.
        if (pe == local_experts)
            stage_rows(args, receiver, shared, (rank % 2) * row_bytes, 2 * row_bytes, workspace.address, row_bytes);
        const auto send = workspace.address + SharedScratch;
        static_assert(tokens * local_experts * row_bytes == ReturnBytes);
        if (round && pe < local_experts)
            stage_rows(
                args, receiver, sources.packed[pe], tokens * row_bytes, row_bytes, send + pe * row_bytes,
                local_experts * row_bytes
            );
        wse::init_block_group(args).sync();
        peer::Endpoint remote;
        if (round) {
            if (!pe) publish_and_wait(args, receiver, rank, control, false);
            wse::init_block_group(args).sync();
            remote = {send + ReturnBytes, 0, ReturnBytes, device, core, 1, 0};
        } else {
            remote = *reinterpret_cast<const peer::Endpoint *>(table.address + sizeof(CombineSources));
        }
        combine_expert_residual(sources, receiver, reinterpret_cast<BF *>(landing), pe, local, remote);
        pipe_sync();
        if (round) {
            // Do not let the next layer overwrite receive SRAM until all PEs have drained their loads.
            wse::init_block_group(args).sync();
            if (!pe) publish_and_wait(args, receiver, rank, control, true);
        }
        group.sync();
    });
}
