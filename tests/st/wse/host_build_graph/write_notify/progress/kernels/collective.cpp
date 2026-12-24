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
#include "tensor.h"
#include <wse/collective.h>
#include <stdexcept>
#include <unistd.h>

extern "C" void kernel_entry(int64_t *args) {
    const auto group = wse::init_group(args, 0);
    const auto rank = group.rank();
    auto address = [&](unsigned index) {
        const auto &view = *reinterpret_cast<const Tensor *>(args[index]);
        return view.buffer.addr + view.start_offset;
    };
    const auto from = static_cast<uint32_t>(address(0) - args[2]);
    const auto to = static_cast<uint32_t>(address(1) - args[3]);
    const auto notify = to + 64;
    if (rank == 1) {
        // The graph owns this scratch root. The collective owns its arrival and target words.
        auto *state = reinterpret_cast<uint32_t *>(address(1) + 64);
        state[0] = state[1] = 0;
    }
    group.sync();
    if (rank == 1 && write(static_cast<int>(args[4]), "x", 1) != 1)
        throw std::runtime_error("cannot release managed DMA");
    // The sender's PE still owns the managed ticket on entry. AllToAllV
    // checks has_tickets before taking the same hardware slots.
    const wse::AllToAllVSend send{1, from, to, 64, notify};
    if (rank == 0) wse::alltoallv(args, group, &send, 1, {});
    else wse::alltoallv(args, group, nullptr, 0, {notify, 64});
    group.sync();
    const auto &port = wse::dma_port(args);
    if (port.has_tickets(port.engine, get_pe_id())) throw std::runtime_error("collective left a live ticket");
    if (rank == 0 && args[5]) throw std::runtime_error("injected collective failure");
}
