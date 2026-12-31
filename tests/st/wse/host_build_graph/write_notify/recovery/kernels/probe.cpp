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
#include "wse/dma.h"
#include "wse/host/barrier.h"
#include <dlfcn.h>
#include <chrono>
#include <poll.h>
#include <stdexcept>
#include <unistd.h>

extern "C" void kernel_entry(int64_t *args) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(args[0]);
    auto *out = reinterpret_cast<uint8_t *>(tensor.buffer.addr) + tensor.start_offset;
    const auto notify = [&](const char *phase) {
        if (write(static_cast<int>(args[3]), phase, 1) != 1) throw std::runtime_error("WSE probe notification failed");
    };
    const bool fault = args[2];
    if (args[1] == 0) {
        using Watch = void (*)(void *, decltype(wse::DmaPort::has_tickets));
        const auto watch = reinterpret_cast<Watch>(dlsym(RTLD_DEFAULT, "wse_watch_dma"));
        if (!watch) throw std::runtime_error("missing DMA gate");
        const auto &port = wse::dma_port(args);
        watch(port.engine, port.has_tickets);
        return;
    }
    if (args[1] != 2) {
        if (fault && args[1] == 4) notify("X");
        out[0] = args[1];
        return;
    }

    const auto *context = reinterpret_cast<const LocalContext *>(args[SPMD_LOCAL_CONTEXT_INDEX]);
    const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(40);
    const auto pe = get_pe_id(args);
    const auto await_release = [&] {
        pollfd event{static_cast<int>(args[4]), POLLIN, 0};
        char token;
        if (poll(&event, 1, 45000) != 1 || read(event.fd, &token, 1) != 1)
            throw std::runtime_error("WSE producer gate timed out");
    };
    if (pe == 2) {
        notify("P");
        while (!context->run_failed->load(std::memory_order_acquire)) {
            if (std::chrono::steady_clock::now() >= limit) throw std::runtime_error("WSE cancellation never arrived");
        }
        notify("F");
        await_release();
        return;
    }
    if (pe == 3) {
        // PE 0 has returned, but the Core must not publish the Block until PE 3 returns.
        auto &barrier = *static_cast<wse::ReusableBarrier *>(context->block_group.context);
        if (!barrier.wait_for_departure(0, limit)) throw std::runtime_error("WSE producer PE 0 did not return");
        notify("E");
        await_release();
        if (fault) throw std::runtime_error("injected producer fault");
    }
    for (unsigned i = pe == 0 ? 0 : 32; i < (pe == 0 ? 32u : 64u); ++i)
        out[i] = 63 - i;
}
