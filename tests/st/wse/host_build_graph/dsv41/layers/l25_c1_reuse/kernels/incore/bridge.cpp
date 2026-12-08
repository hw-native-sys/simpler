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
#include <wse/dma.h>
#include <wse/group.h>
#include <wse/pipe_sync.h>
#include "tensor.h"
#include "sram_args.h"
#include "layout.h"
#include <cstring>
#include <stdexcept>
// These are relative private-view offsets and physical endpoints, never peer pointers.
struct Transfer {
    uint64_t source_device, source_core, source_offset;
    uint64_t destination_device, destination_core, destination_offset;
    uint64_t bytes, mail_offset;
};
extern "C" void kernel_entry(int64_t *args) {
    const auto &local = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &mail = *reinterpret_cast<const Tensor *>(args[1]);
    const auto &table = *reinterpret_cast<const Tensor *>(args[2]);
    const unsigned device = args[3], count = args[4], core = get_core_id(), pe = get_pe_id(), part = args[5];
    wse::SramView view;
    if (local.dtype != DataType::UINT8 || !local.is_contiguous || local.numel() < layer25::Bytes ||
        !wse::make_sram_view(args, local, view, core))
        throw std::runtime_error("layer bridge private view outside executing Core");
    if (table.dtype != DataType::UINT8 || !table.is_contiguous || table.numel() < count * sizeof(Transfer) ||
        mail.dtype != DataType::UINT8 || !mail.is_contiguous)
        throw std::runtime_error("layer bridge table or home GM view invalid");
    auto fits = [](uint64_t offset, uint64_t bytes, uint64_t extent) {
        return offset <= extent && bytes <= extent - offset;
    };
    wse::SramView non_global;
    if (wse::make_sram_view(args, mail, non_global) || wse::make_sram_view(args, table, non_global))
        throw std::runtime_error("layer bridge exchange/table must use declared home GM, not Core SRAM");
    auto *arena = reinterpret_cast<uint8_t *>(local.buffer.addr) + local.start_offset;
    auto *shared = reinterpret_cast<uint8_t *>(mail.buffer.addr) + mail.start_offset;
    const auto *transfers =
        reinterpret_cast<const Transfer *>(reinterpret_cast<const uint8_t *>(table.buffer.addr) + table.start_offset);
    auto group = wse::init_group(args, 0);
    if (group.size() != 120 || group.rank() != 4 * core + pe)
        throw std::runtime_error("layer bridge all-PE ordered membership mismatch");
    for (unsigned i = 0; i < count; ++i) {
        const auto &t = transfers[i];
        if (!t.bytes || t.source_device >= 4 || t.destination_device >= 4 || t.source_core >= 30 ||
            t.destination_core >= 30 || !fits(t.source_offset, t.bytes, local.numel()) ||
            !fits(t.destination_offset, t.bytes, local.numel()) || !fits(t.mail_offset, t.bytes, mail.numel()))
            throw std::runtime_error("layer bridge transfer exceeds declared ordinary Tensor views");
    }
    if (part == 0) {
        for (unsigned i = 0; i < count; ++i) {
            const auto &t = transfers[i];
            if (t.source_device != device || t.source_core != core) continue;
            const uint64_t first = t.bytes * pe / 4, end = t.bytes * (pe + 1) / 4;
            std::memcpy(shared + t.mail_offset + first, arena + t.source_offset + first, end - first);
        }
        pipe_sync();
        group.sync();
        return;
    }
    for (unsigned i = 0; i < count; ++i) {
        const auto &t = transfers[i];
        if (t.destination_device != device || t.destination_core != core) continue;
        const uint64_t first = t.bytes * pe / 4, end = t.bytes * (pe + 1) / 4;
        if (end == first) continue;
        auto request = wse::dma_submit(
            args, {reinterpret_cast<uint64_t>(arena + t.destination_offset + first),
                   reinterpret_cast<uint64_t>(shared + t.mail_offset + first), 1, end - first, 0, 0});
        wse::dma_wait(args, request);
        wse::dma_release(args, request);
    }
    pipe_sync();
    group.sync();
}
