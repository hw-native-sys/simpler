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
#include <array>
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"
#include <wse/collective.h>
#include "../../../../common/collective_group.h"
#include <wse/pipe_sync.h>
#include "sram_args.h"
#include "../orchestration/layout.h"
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

struct SelBcastPlan {
    uint32_t in_bcast;
    uint32_t size;
    std::array<uint32_t, 81> indices;
    std::array<wse::CollectiveBuffer, 81> buffers;
};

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
    round_bf16(routed);
    TADD(moe, routed, moe);
    round_bf16(moe);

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
    T *row(const peer::Endpoint &ep, unsigned index, unsigned count) const {
        const unsigned bytes = count * sizeof(T);
        if (!local(ep) || uint64_t(index) * bytes + bytes > ep.extent) __builtin_trap();
        return reinterpret_cast<T *>(ep.sram + uint64_t(index) * bytes);
    }
};

void combine_expert_residual(
    const dsv41::ffn::CombineSources &sources, const Receiver &receiver, unsigned rank, unsigned pe, uint8_t *frame
) {
    auto *pre_mix = reinterpret_cast<float *>(frame + dsv41::ffn::XBytes);
    for (unsigned token = pe; token < tokens; token += 4) {
        auto *pending = frame + token * streams * width * sizeof(BF);
        auto *output = reinterpret_cast<BF *>(pending);
        Vec low, high;
        TEXPANDS(low, 0.0f);
        TEXPANDS(high, 0.0f);
        const auto &choice = *receiver.row<Selection>(sources.selection[token], 0, 1);
        unsigned seen = 0;
        for (unsigned k = 0; k < top_k; ++k) {
            const auto expert = static_cast<unsigned>(choice.ids[k]);
            if (expert >= top_k || (seen & (1u << expert))) __builtin_trap();
            seen |= 1u << expert;

            BF *values;
            if (expert < local_experts) {
                values = receiver.row<BF>(sources.packed[expert], token, width);
            } else {
                const auto row = token * (top_k - local_experts) + expert - local_experts;
                values = receiver.row<BF>(sources.remote, row, width);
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

        const auto &packet = sources.packed[local_experts];
        constexpr unsigned compact = tokens * width * sizeof(BF);
        if (packet.extent != compact && packet.extent != 2 * compact) __builtin_trap();
        auto *shared = receiver.row<BF>(packet, packet.extent == compact ? token : 2 * token + rank % 2, width);
        Vec shared_low, shared_high;
        load_bf16(shared_low, shared);
        load_bf16(shared_high, shared + tile_width);
        auto *post_z = receiver.row<BF>(sources.post_z, token, streams * width);
        const auto *coeff = receiver.row<float>(sources.coefficients, token, 24);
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
    const unsigned rank = args[3], device = args[4], core = get_core_id(args);
    const auto &plan_tensor = *reinterpret_cast<const Tensor *>(args[2]);
    auto *plan_bytes = reinterpret_cast<uint8_t *>(plan_tensor.buffer.addr) + plan_tensor.start_offset;
    operator_linx::invoke(args, [&] {
        auto group = wse::init_group(args, args[5]);
        pipe_sync();
        group.sync();
        if (get_pe_id() == 0) {
            const auto *words = reinterpret_cast<const uint32_t *>(plan_bytes);
            const uint32_t sel_off = words[3];
            if (sel_off) {
                const auto &sb = *reinterpret_cast<const SelBcastPlan *>(plan_bytes + sel_off);
                if (sb.in_bcast) {
                    if (sb.size == 80) {
                        std::array<uint32_t, 80> idx{};
                        std::array<wse::CollectiveBuffer, 80> buf{};
                        for (unsigned i = 0; i < 80; ++i) {
                            idx[i] = sb.indices[i];
                            buf[i] = sb.buffers[i];
                        }
                        wse::broadcast(args, dsv41::collective_group(group, idx), buf, 384u);
                    } else {
                        wse::broadcast(args, dsv41::collective_group(group, sb.indices), sb.buffers, 384u);
                    }
                }
            }
            static constexpr auto indices = [] {
                std::array<uint32_t, 120> ranks{};
                for (unsigned i = 0; i < 120; ++i)
                    ranks[i] = 4 * i;
                return ranks;
            }();
            const auto *sends = reinterpret_cast<const wse::AllToAllVSend *>(words + 4);
            wse::alltoallv(args, dsv41::collective_group(group, indices), sends, words[0], {words[1], words[2]});
        }
        if (rank >= 80) return;
        wse::init_block_group(args).sync();
        const Receiver receiver{device, core};
        wse::SramView frame, table;
        if (core != rank / 4 || !wse::make_sram_view(args, *reinterpret_cast<const Tensor *>(args[0]), frame, core) ||
            !wse::make_sram_view(args, *reinterpret_cast<const Tensor *>(args[1]), table, core) ||
            table.bytes != sizeof(dsv41::ffn::CombineSources) || frame.bytes < dsv41::ffn::OutputBytes)
            __builtin_trap();
        const auto &sources = *reinterpret_cast<const dsv41::ffn::CombineSources *>(table.address);
        combine_expert_residual(sources, receiver, rank, get_pe_id(), reinterpret_cast<uint8_t *>(frame.address));
        pipe_sync();
    });
}
