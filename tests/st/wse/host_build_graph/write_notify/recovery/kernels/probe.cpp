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
#include "sram_layout.h"
#include "wse/host/barrier.h"
#include <chrono>
#include <cstddef>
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
    if (args[1] != 2) {
        if (fault) notify("X");
        out[0] = args[1];
        return;
    }

    const auto *context = reinterpret_cast<const LocalContext *>(args[SPMD_LOCAL_CONTEXT_INDEX]);
    const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(40);
    const auto pe = get_pe_id(args);
    if (pe == 2) {
        notify("P");
        while (!context->run_failed->load(std::memory_order_acquire)) {
            if (std::chrono::steady_clock::now() >= limit) throw std::runtime_error("WSE cancellation never arrived");
        }
        notify("F");
        return;
    }
    if (pe == 3) {
        // PE 0 has returned, but the Core must not publish the Block until PE 3 returns.
        auto &barrier = *static_cast<wse::ReusableBarrier *>(context->block_group.context);
        if (!barrier.wait_for_departure(0, limit)) throw std::runtime_error("WSE producer PE 0 did not return");
        const auto *core = reinterpret_cast<const wse::CoreControl *>(
            args[SPMD_GLOBAL_CONTEXT_INDEX] - offsetof(wse::CoreControl, global)
        );
        const auto &task = *core->blocks[core->head].task;
        if (task.ref != context->task_ref || task.completion.increments != 1 || !task.completion.address ||
            __atomic_load_n(task.completion.address, __ATOMIC_ACQUIRE) != task.completion.target - 1)
            throw std::runtime_error("WSE producer completion must remain pending");
        notify("E");
        pollfd event{static_cast<int>(args[4]), POLLIN, 0};
        if (poll(&event, 1, 45000) != 1 || !(event.revents & POLLIN))
            throw std::runtime_error("WSE producer gate timed out");
        if (fault) throw std::runtime_error("injected producer fault");
    }
    for (unsigned i = pe == 0 ? 0 : 32; i < (pe == 0 ? 32u : 64u); ++i)
        out[i] = 63 - i;
}
