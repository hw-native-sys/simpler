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
#include "intrinsic.h"
#include "handoff.h"
#include "tensor.h"
#include <wse/collective.h>
#include <wse/group.h>
#include <stdexcept>
#include <unistd.h>

extern "C" void kernel_entry(int64_t *args) {
    const auto barrier = wse::init_group(args, 0);
    const auto rank = barrier.rank();
    auto address = [&](unsigned index) {
        const auto &view = *reinterpret_cast<const Tensor *>(args[index]);
        return view.buffer.addr + view.start_offset;
    };
    const auto &table = *reinterpret_cast<const Handoff *>(address(2 + rank));
    const auto to = static_cast<uint32_t>(address(1) - table.destination_base);
    if (rank == 1) {
        // The graph owns this scratch root. The collective owns its arrival and target words.
        auto *state = reinterpret_cast<uint32_t *>(address(1) + 64);
        state[0] = state[1] = 0;
    }
    barrier.sync();
    if (rank == 1 && write(static_cast<int>(args[4]), "x", 1) != 1)
        throw std::runtime_error("cannot release managed DMA");
    // The sender's PE still owns the managed ticket on entry. AllToAllV
    // checks has_tickets before taking the same hardware slots.
    if (rank == 0) {
        auto send = table.send;
        send.dst_offset += to;
        send.notify_offset += to;
        wse::alltoallv(args, table.group, &send, 1, {});
    } else {
        auto receive = table.receive;
        receive.notify_offset += to;
        wse::alltoallv(args, table.group, nullptr, 0, receive);
    }
    barrier.sync();
    const auto &port = wse::dma_port(args);
    if (port.has_tickets(port.engine, get_pe_id())) throw std::runtime_error("collective left a live ticket");
    if (rank == 0 && args[5]) throw std::runtime_error("injected collective failure");
}
