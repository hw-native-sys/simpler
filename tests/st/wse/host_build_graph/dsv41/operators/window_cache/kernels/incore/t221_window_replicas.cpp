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
#include <wse/collective.h>
#include <wse/pipe_sync.h>
#include "../../../../kernels/incore/kernel.h"
#include "../orchestration/layout.h"
#include "intrinsic.h"
#include "tensor.h"

namespace {
uint8_t *address(const Tensor &tensor) {
    return reinterpret_cast<uint8_t *>(tensor.buffer.addr) + tensor.start_offset * get_element_size(tensor.dtype);
}
}  // namespace
extern "C" void kernel_entry(int64_t *args) {
    namespace L = dsv41::window_cache::layout;
    auto tensor = [&](unsigned index) -> const Tensor & {
        return *reinterpret_cast<const Tensor *>(args[index]);
    };
    const unsigned pe = get_pe_id(args);
    auto group = wse::init_group(args, args[3]);
    auto *ws = address(tensor(2));
    const bool receiver = args[4];
    const auto *hdr = receiver ? reinterpret_cast<const L::Header *>(ws + L::HeaderOff) : nullptr;
    auto field = [&](unsigned offset) {
        return ws + (offset - (receiver ? 0u : L::ReceiveFlag - (address(tensor(0)) - ws)));
    };
    auto word = [&](unsigned offset) {
        return *reinterpret_cast<const uint32_t *>(field(offset));
    };
    pipe_sync();
    group.sync();
    for (unsigned ret = 0; ret < 4; ++ret) {
        if (!pe &&
            ((receiver ? hdr->gather_mask : *reinterpret_cast<const uint32_t *>(address(tensor(1)))) & (1u << ret))) {
            const uint8_t *tbl = field(L::GatherTblBaseOff + ret * L::GatherTblStride);
            if (word(L::GatherSize + 4 * ret) == 8u) {
                const auto &t = *reinterpret_cast<const L::Table<8> *>(tbl);
                wse::gather(args, t.group, t.buffers, L::ShardBytes);
            } else {
                const auto &t = *reinterpret_cast<const L::Table<9> *>(tbl);
                wse::gather(args, t.group, t.buffers, L::ShardBytes);
            }
        }
        pipe_sync();
        group.sync();
    }
    if (word(L::Representative)) {
        if (!pe) {
            const unsigned ret = hdr->rep_ret;
            for (unsigned local = 0; local < 8; ++local) {
                peer::copy_bytes(
                    ws + L::RetBufOff + local * L::ShardBytes,
                    ws + L::GatherDstOff + hdr->gather_perm[ret][local] * L::ShardBytes, L::ShardBytes
                );
            }
            pipe_sync();
            const auto &ag = *reinterpret_cast<const L::Table<4> *>(ws + L::AgTblOff);
            wse::allgather(args, ag.group, ag.buffers, L::ReticleBytes);
            pipe_sync();
            for (unsigned r = 0; r < 4; ++r) {
                for (unsigned local = 0; local < 8; ++local) {
                    const unsigned rank = 4u * local + r;
                    peer::copy_bytes(
                        ws + L::BcastSrcOff + rank * L::ShardBytes, ws + L::AgDstOff + (r * 8u + local) * L::ShardBytes,
                        L::ShardBytes
                    );
                }
            }
        }
    }
    pipe_sync();
    group.sync();
    if (!pe && (receiver ? hdr->is_recv : *reinterpret_cast<const uint32_t *>(address(tensor(0))))) {
        const auto &bc = *reinterpret_cast<const L::Table<20> *>(ws + L::BcastTblOff);
        wse::broadcast(args, bc.group, bc.buffers, L::FullBytes);
    }
    pipe_sync();
    wse::init_block_group(args).sync();
    if (args[4]) {
        auto *window = address(tensor(0));
        const auto &slots = tensor(1);
        auto *slot_data = reinterpret_cast<const uint32_t *>(address(slots));
        const auto *sources = ws + L::BcastDstOff;
        const unsigned valid_rows = args[5];
        unsigned written[8];
        for (unsigned token = 0; token < valid_rows; ++token) {
            written[token] = slot_data[token * slots.strides[0]];
            if (written[token] >= 256) __builtin_trap();
        }
        for (unsigned token = 0; token < valid_rows; ++token) {
            bool latest = true;
            for (unsigned next = token + 1; next < valid_rows; ++next)
                if (written[next] == written[token]) latest = false;
            if (!latest) continue;
            auto *record = window + written[token] * 544;
            const auto *chunk = sources + (4 * token + pe) * 136;
            peer::copy_bytes(record + pe * 128, chunk, 128);
            peer::copy_bytes(record + 512 + pe * 8, chunk + 128, 8);
        }
    }
    pipe_sync();
    group.sync();
}
