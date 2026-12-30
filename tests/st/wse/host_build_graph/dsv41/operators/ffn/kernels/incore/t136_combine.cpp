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
#include "../../../../kernels/incore/kernel.h"
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"
#include "sram_args.h"
#include "../orchestration/layout.h"
#include "kernel.h"
#include <wse/collective.h>
#include <wse/pipe_sync.h>

using namespace pto;

namespace {
using namespace dsv41::combine;
constexpr unsigned tokens = 8, local_experts = 3, top_k = 6;

struct Selection {
    int32_t ids[top_k];
    float weights[top_k];
};
static_assert(sizeof(Selection) == 48);

void combine_expert_residual(
    const int64_t *args, const uint8_t *arena, const Selection *selections, BF *shared_rows, unsigned pe,
    uint8_t *frame, float *pre_mix
) {
    auto data = [&](unsigned index) {
        const auto &v = *reinterpret_cast<const Tensor *>(args[index]);
        return v.buffer.addr + v.start_offset;
    };
    auto source = [&](unsigned field) {
        const unsigned slot = args[15 + field];
        return slot >= 16384 ? reinterpret_cast<uint64_t>(arena + slot) : data(slot);
    };
    for (unsigned token = pe; token < tokens; token += 4) {
        auto *pending = frame + token * streams * width * sizeof(BF);
        auto *output = reinterpret_cast<BF *>(pending);
        Vec low, high;
        TEXPANDS(low, 0.0f);
        TEXPANDS(high, 0.0f);
        const auto &choice = selections[token];
        unsigned seen = 0;
        for (unsigned k = 0; k < top_k; ++k) {
            const auto expert = static_cast<unsigned>(choice.ids[k]);
            if (expert >= top_k || (seen & (1u << expert))) __builtin_trap();
            seen |= 1u << expert;

            BF *values;
            if (expert < local_experts) {
                values = reinterpret_cast<BF *>(source(expert)) + token * width;
            } else {
                const unsigned first = args[20], piece = std::min<unsigned>(token, 11 - first);
                const auto row = (token - piece) * (top_k - local_experts) + expert - local_experts;
                values = reinterpret_cast<BF *>(data(first + piece)) + row * width;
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
        auto *post_z = reinterpret_cast<BF *>(source(3)) + token * streams * width;
        const auto *coeff = reinterpret_cast<const float *>(source(4)) + token * 24;
        VecTileM32<float, 1, streams> mix;
        global_tensor<const float, RowMajor<1, streams>> coeff_source(coeff);
        global_tensor<float, RowMajor<1, streams>> dest(pre_mix + token * streams);
        TLOAD(mix, coeff_source);
        TSTORE(dest, mix);

        finish_half(low, shared_low, post_z, coeff, output);
        finish_half(high, shared_high, post_z + tile_width, coeff, output + tile_width);
    }
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    const unsigned rank = args[12], pe = get_pe_id();
    const uint64_t dev_core = static_cast<uint64_t>(args[13]);
    const uint32_t device = static_cast<uint32_t>(dev_core);
    const uint32_t local_core = static_cast<uint32_t>(dev_core >> 32);
    operator_linx::invoke(args, [&] {
        if (rank >= 80) {
            if (!pe) {
                const unsigned count = args[15];
                for (unsigned i = 0; i < count; ++i) {
                    const uint64_t s0 = static_cast<uint64_t>(args[16 + 2 * i]);
                    const uint64_t s1 = static_cast<uint64_t>(args[17 + 2 * i]);
                    const uint32_t src_off = static_cast<uint32_t>(s0 & 0xffffffffu);
                    const uint32_t dst_off = static_cast<uint32_t>(s0 >> 32);
                    const uint32_t bytes = static_cast<uint32_t>(s1 & 0xffffffu);
                    const uint32_t notify_off = static_cast<uint32_t>((s1 >> 24) & 0x7ffffffu);
                    const uint32_t dst_core = static_cast<uint32_t>(s1 >> 51);
                    wse::CollectiveGroup<2> pair{0u, {{{device, local_core}, {device, dst_core}}}};
                    wse::AllToAllVSend send{1u, src_off, dst_off, bytes, notify_off};
                    wse::alltoallv(args, pair, &send, 1u, {0u, 0u});
                }
            }
            pipe_sync();
            return;
        }
        auto field = [&](unsigned index) {
            const auto &v = *reinterpret_cast<const Tensor *>(args[index]);
            return reinterpret_cast<uint8_t *>(v.buffer.addr + v.start_offset);
        };
        const auto *arena = field(0);
        auto *arena_mut = const_cast<uint8_t *>(arena);
        if (!pe) {
            const auto &ext = *reinterpret_cast<const dsv41::ffn::ExtRecvTable *>(arena + dsv41::ffn::ExtInfoOffset);
            for (unsigned i = 0; i < ext.count; ++i) {
                const auto &e = ext.entries[i];
                wse::CollectiveGroup<2> pair{1u, {{{device, e.src_core}, {device, local_core}}}};
                wse::alltoallv(args, pair, nullptr, 0u, {e.notify_offset, e.bytes});
            }
            const auto *plan = arena + dsv41::ffn::PlanOffset + 64;
            const auto &hdr = *reinterpret_cast<const wse::CollectiveGroup<80> *>(plan);
            const auto send_count = *reinterpret_cast<const uint32_t *>(plan + sizeof(hdr));
            const auto &recv = *reinterpret_cast<const wse::AllToAllVReceive *>(plan + sizeof(hdr) + 4);
            const auto *sends = reinterpret_cast<const wse::AllToAllVSend *>(plan + sizeof(hdr) + 12);
            wse::alltoallv(args, hdr, sends, send_count, recv);
        }
        pipe_sync();
        auto group = wse::init_group(args, args[14]);
        group.sync();
        const auto &sel_hdr =
            *reinterpret_cast<const dsv41::ffn::SelGatherHeader *>(arena + dsv41::ffn::SelGatherHdrOff);
        if (!pe && sel_hdr.gather_n) {
            const uint8_t *tbl = arena + dsv41::ffn::SelGatherTblOff;
            auto run_sg = [&](auto tag) {
                const auto &g = *reinterpret_cast<const dsv41::ffn::Table<decltype(tag)::value> *>(tbl);
                wse::gather(args, g.group, g.buffers, 48u);
            };
            switch (sel_hdr.gather_n) {
            case 2u:
                run_sg(std::integral_constant<size_t, 2>{});
                break;
            case 3u:
                run_sg(std::integral_constant<size_t, 3>{});
                break;
            case 4u:
                run_sg(std::integral_constant<size_t, 4>{});
                break;
            case 5u:
                run_sg(std::integral_constant<size_t, 5>{});
                break;
            case 6u:
                run_sg(std::integral_constant<size_t, 6>{});
                break;
            case 7u:
                run_sg(std::integral_constant<size_t, 7>{});
                break;
            case 8u:
                run_sg(std::integral_constant<size_t, 8>{});
                break;
            case 9u:
                run_sg(std::integral_constant<size_t, 9>{});
                break;
            default:
                __builtin_trap();
            }
        }
        pipe_sync();
        group.sync();
        if (!pe && sel_hdr.is_root) {
            for (unsigned t = 0; t < 8; ++t)
                peer::copy_bytes(
                    arena_mut + dsv41::ffn::GatherOffset + t * 48u,
                    arena_mut + dsv41::ffn::SelGatherDstOff + sel_hdr.perm[t] * 48u, 48u
                );
            pipe_sync();
        }
        if (!pe) {
            const auto *bcast = arena + dsv41::ffn::BroadcastOffset;
            const auto &bgroup = *reinterpret_cast<const wse::CollectiveGroup<80> *>(bcast);
            constexpr size_t BufOff = (sizeof(wse::CollectiveGroup<80>) + 3u) & ~3u;
            const auto &bbufs = *reinterpret_cast<const std::array<wse::CollectiveBuffer, 80> *>(bcast + BufOff);
            wse::broadcast(args, bgroup, bbufs, dsv41::ffn::SelectionBytes);
        }
        pipe_sync();
        wse::init_block_group(args).sync();
        const auto *selections = reinterpret_cast<const Selection *>(arena + dsv41::ffn::SelectionOffset);
        combine_expert_residual(
            args, arena, selections, reinterpret_cast<BF *>(field(1)), pe, field(2), reinterpret_cast<float *>(field(3))
        );
        pipe_sync();
        group.sync();
    });
}
