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
#include "../../../../common/ep2_exchange.h"
#include "sram_args.h"
#include "../orchestration/layout.h"
#include "combine_math.h"
#include <wse/collective.h>
#include <wse/pipe_sync.h>
#include "../../../../common/peer.h"
#include "../../../../common/linx_core_context.h"

using namespace pto;

namespace {
using namespace dsv41::combine;
constexpr unsigned tokens = 8, local_experts = 3, top_k = 6;

struct Selection {
    int32_t ids[top_k];
    float weights[top_k];
};
static_assert(sizeof(Selection) == 48);

// ACK reuses the drained TX prefix and writes to a separate word beyond both counters.
void publish_and_wait(int64_t *args, uint64_t control, bool consumed) {
    using namespace dsv41::ffn;
    const uint64_t local_tx = args[7], remote_tx = args[8];
    const unsigned notify_offset = consumed ? AckOffset : ReadyOffset;
    const unsigned bytes = consumed ? sizeof(uint32_t) : ReturnBytes;
    dsv41::ep2::exchange(
        args, peer_rank(control), local_tx, remote_tx, consumed ? AckSinkOffset : ReturnBytes, bytes, notify_offset,
        epoch(control)
    );
}

void combine_expert_residual(
    const dsv41::ffn::CombineInputs &sources, const Selection *selections, BF *shared_rows, unsigned pe, uint8_t *frame
) {
    auto *pre_mix = reinterpret_cast<float *>(frame + dsv41::ffn::XBytes);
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
                values = reinterpret_cast<BF *>(sources.packed[expert]) + token * width;
            } else {
                const auto row = token * (top_k - local_experts) + expert - local_experts;
                values = reinterpret_cast<BF *>(sources.remote) + row * width;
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
        auto *post_z = reinterpret_cast<BF *>(sources.post_z) + token * streams * width;
        const auto *coeff = reinterpret_cast<const float *>(sources.coefficients) + token * 24;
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
    const unsigned rank = args[2], pe = get_pe_id();
    const uint64_t dev_core = static_cast<uint64_t>(args[3]);
    const uint32_t device = static_cast<uint32_t>(dev_core);
    const uint32_t local_core = static_cast<uint32_t>(dev_core >> 32);
    operator_linx::invoke(args, [&] {
        if (rank >= 80) {
            if (!pe) {
                const unsigned count = args[5];
                for (unsigned i = 0; i < count; ++i) {
                    const uint64_t s0 = static_cast<uint64_t>(args[6 + 2 * i]);
                    const uint64_t s1 = static_cast<uint64_t>(args[7 + 2 * i]);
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
        const auto *arena = reinterpret_cast<const uint8_t *>(static_cast<uint64_t>(args[6]));
        auto *arena_mut = const_cast<uint8_t *>(arena);
        if (!pe) {
            const auto &ext = *reinterpret_cast<const dsv41::ffn::ExtRecvTable *>(arena + dsv41::ffn::ExtInfoOffset);
            for (unsigned i = 0; i < ext.count; ++i) {
                const auto &e = ext.entries[i];
                wse::CollectiveGroup<2> pair{1u, {{{device, e.src_core}, {device, local_core}}}};
                wse::alltoallv(args, pair, nullptr, 0u, {e.notify_offset, e.bytes});
            }
            const auto *plan = reinterpret_cast<const uint8_t *>(static_cast<uint64_t>(args[5]));
            const auto &hdr = *reinterpret_cast<const wse::CollectiveGroup<80> *>(plan);
            const auto send_count = *reinterpret_cast<const uint32_t *>(plan + sizeof(hdr));
            const auto &recv = *reinterpret_cast<const wse::AllToAllVReceive *>(plan + sizeof(hdr) + 4);
            const auto *sends = reinterpret_cast<const wse::AllToAllVSend *>(plan + sizeof(hdr) + 12);
            wse::alltoallv(args, hdr, sends, send_count, recv);
        }
        pipe_sync();
        const uint64_t control = args[4];
        const unsigned round = dsv41::ffn::epoch(control);
        auto group = wse::init_group(args, control & 7);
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
        const auto &sources = *reinterpret_cast<const dsv41::ffn::CombineInputs *>(arena);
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
        const auto &frame = *reinterpret_cast<const Tensor *>(args[0]);
        auto *local = reinterpret_cast<uint8_t *>(frame.buffer.addr + frame.start_offset);
        if (round) {
            // AllToAllV delivered both origins. Interleave the second eight rows in token-major order.
            constexpr unsigned row_bytes = width * sizeof(BF);
            static_assert(tokens * local_experts * row_bytes == dsv41::ffn::ReturnBytes);
            if (pe < local_experts) {
                auto *tx = reinterpret_cast<uint8_t *>(sources.shared + dsv41::ffn::SharedScratch);
                auto *src = reinterpret_cast<uint8_t *>(sources.packed[pe]) + tokens * row_bytes;
                for (unsigned t = 0; t < tokens; ++t)
                    peer::copy_bytes(tx + (t * local_experts + pe) * row_bytes, src + t * row_bytes, row_bytes);
            }
            pipe_sync();
            wse::init_block_group(args).sync();
            if (!pe) publish_and_wait(args, control, false);
            wse::init_block_group(args).sync();
        }
        combine_expert_residual(sources, selections, reinterpret_cast<BF *>(sources.shared), pe, local);
        pipe_sync();
        if (round) {
            // Do not let the next layer overwrite receive SRAM until all PEs have drained their loads.
            wse::init_block_group(args).sync();
            if (!pe) publish_and_wait(args, control, true);
        }
        group.sync();
    });
}
