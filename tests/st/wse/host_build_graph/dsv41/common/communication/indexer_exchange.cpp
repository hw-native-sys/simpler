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
#define DSV41_INDEXER_EXCHANGE_INCORE
#include "indexer_exchange.h"
#include "tensor.h"
#include "intrinsic.h"
#include <array>
#include <wse/collective.h>
#include <wse/group.h>
#include <wse/pipe_sync.h>

namespace {
using dsv41::indexer_exchange::CopySpan;
using dsv41::indexer_exchange::PairRecv;
using dsv41::indexer_exchange::PairSend;
using dsv41::indexer_exchange::PlanHeader;

template <size_t N>
void run_broadcast(int64_t *args, const uint8_t *plan, uint32_t bytes, uint32_t extra_copy_count, uint64_t local_base) {
    const auto &grp = *reinterpret_cast<const wse::CollectiveGroup<N> *>(plan);
    constexpr size_t BufOff = (sizeof(wse::CollectiveGroup<N>) + 3u) & ~3u;
    const auto &bufs = *reinterpret_cast<const std::array<wse::CollectiveBuffer, N> *>(plan + BufOff);
    wse::broadcast(args, grp, bufs, bytes);
    if (extra_copy_count) {
        const auto &table = *reinterpret_cast<const Tensor *>(args[3]);
        const auto *copies = reinterpret_cast<const CopySpan *>(table.buffer.addr + table.start_offset);
        for (uint32_t i = 0; i < extra_copy_count; ++i)
            wse::detail::tile_copy(
                local_base + copies[i].dst_offset, local_base + copies[i].src_offset, copies[i].bytes
            );
    }
}

void run_pairs(int64_t *args, const PlanHeader &hdr, const uint8_t *plan, uint64_t local_base) {
    const auto *spairs = reinterpret_cast<const PairSend *>(plan);
    uint32_t total = 0;
    for (uint32_t i = 0; i < hdr.send_pair_count; ++i)
        total += spairs[i].send_count;
    const auto *sends = reinterpret_cast<const wse::AllToAllVSend *>(spairs + hdr.send_pair_count);
    const auto *rpairs = reinterpret_cast<const PairRecv *>(sends + total);
    const auto *copies = reinterpret_cast<const CopySpan *>(rpairs + hdr.recv_pair_count);
    for (uint32_t i = 0; i < hdr.send_pair_count; ++i)
        wse::alltoallv(args, spairs[i].pair, sends + spairs[i].first_send, spairs[i].send_count, {});
    for (uint32_t i = 0; i < hdr.self_copy_count; ++i)
        wse::detail::tile_copy(local_base + copies[i].dst_offset, local_base + copies[i].src_offset, copies[i].bytes);
    for (uint32_t i = 0; i < hdr.recv_pair_count; ++i)
        wse::alltoallv(args, rpairs[i].pair, nullptr, 0, {rpairs[i].notify_offset, rpairs[i].bytes});
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    auto address = [&](unsigned i) {
        const auto &view = *reinterpret_cast<const Tensor *>(args[i]);
        return reinterpret_cast<const uint8_t *>(view.buffer.addr + view.start_offset);
    };
    const auto &header = *reinterpret_cast<const Tensor *>(args[0]);
    if (header.nbytes() < sizeof(uint32_t)) __builtin_trap();
    const auto *base = address(0);
    const auto fragments = *reinterpret_cast<const uint32_t *>(base);
    const bool broadcast = fragments & dsv41::indexer_exchange::BroadcastFlag;
    const auto *joined = dsv41::indexer_exchange::joined_input(args, broadcast ? 2 : 0, fragments);
    if (!broadcast && (fragments >> 16) < offsetof(PlanHeader, header_offset)) __builtin_trap();
    const auto &hdr = *reinterpret_cast<const PlanHeader *>(broadcast ? base : joined);
    if (broadcast != bool(hdr.n_ranks)) __builtin_trap();
    auto group = wse::init_group(args, hdr.group);
    pipe_sync();
    group.sync();
    if (get_pe_id() == 0) {
        if (hdr.n_ranks) {
            const auto *plan = joined;
            const auto &metadata = *reinterpret_cast<const Tensor *>(args[1]);
            const auto *end = address(1) + metadata.nbytes();
            const auto &info = *reinterpret_cast<const PlanHeader::Broadcast *>(end - sizeof(PlanHeader::Broadcast));
            const uint64_t local_base = info.extra_copy_count ? reinterpret_cast<uint64_t>(base) -
                                                                    *reinterpret_cast<const uint32_t *>(address(1)) :
                                                                0;
            switch (hdr.n_ranks) {
            case 2:
                run_broadcast<2>(args, plan, info.bytes, info.extra_copy_count, local_base);
                break;
            case 3:
                run_broadcast<3>(args, plan, info.bytes, info.extra_copy_count, local_base);
                break;
            case 4:
                run_broadcast<4>(args, plan, info.bytes, info.extra_copy_count, local_base);
                break;
            case 5:
                run_broadcast<5>(args, plan, info.bytes, info.extra_copy_count, local_base);
                break;
            case 6:
                run_broadcast<6>(args, plan, info.bytes, info.extra_copy_count, local_base);
                break;
            case 7:
                run_broadcast<7>(args, plan, info.bytes, info.extra_copy_count, local_base);
                break;
            case 8:
                run_broadcast<8>(args, plan, info.bytes, info.extra_copy_count, local_base);
                break;
            case 9:
                run_broadcast<9>(args, plan, info.bytes, info.extra_copy_count, local_base);
                break;
            case 10:
                run_broadcast<10>(args, plan, info.bytes, info.extra_copy_count, local_base);
                break;
            case 11:
                run_broadcast<11>(args, plan, info.bytes, info.extra_copy_count, local_base);
                break;
            case 15:
                run_broadcast<15>(args, plan, info.bytes, info.extra_copy_count, local_base);
                break;
            case 16:
                run_broadcast<16>(args, plan, info.bytes, info.extra_copy_count, local_base);
                break;
            case 20:
                run_broadcast<20>(args, plan, info.bytes, info.extra_copy_count, local_base);
                break;
            case 24:
                run_broadcast<24>(args, plan, info.bytes, info.extra_copy_count, local_base);
                break;
            case 32:
                run_broadcast<32>(args, plan, info.bytes, info.extra_copy_count, local_base);
                break;
            case 36:
                run_broadcast<36>(args, plan, info.bytes, info.extra_copy_count, local_base);
                break;
            case 40:
                run_broadcast<40>(args, plan, info.bytes, info.extra_copy_count, local_base);
                break;
            case 64:
                run_broadcast<64>(args, plan, info.bytes, info.extra_copy_count, local_base);
                break;
            case 80:
                run_broadcast<80>(args, plan, info.bytes, info.extra_copy_count, local_base);
                break;
            case 120:
                run_broadcast<120>(args, plan, info.bytes, info.extra_copy_count, local_base);
                break;
            default:
                __builtin_trap();
            }
        } else {
            const auto &counts = *reinterpret_cast<const PlanHeader *>(joined);
            if (counts.send_pair_count || counts.recv_pair_count || counts.self_copy_count) {
                const uint64_t local_base =
                    counts.self_copy_count ? reinterpret_cast<uint64_t>(joined) - counts.header_offset : 0;
                run_pairs(args, counts, address(1), local_base);
            }
        }
    }
    pipe_sync();
    group.sync();
}
