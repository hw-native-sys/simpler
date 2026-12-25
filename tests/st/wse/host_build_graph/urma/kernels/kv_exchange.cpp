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
#include "wse/group.h"
#include "wse/urma.h"
#include "tensor.h"
#include <stdexcept>

namespace {
constexpr uint32_t PageBytes = 128 * 320;
constexpr uint32_t Words = PageBytes / sizeof(uint32_t);
constexpr uint32_t Pages[] = {2, 0, 3};
constexpr uint32_t EchoPage = 1;

uint32_t first_word(uint32_t epoch, uint32_t page) { return (epoch * 4 + page) * Words; }

void check_page(const uint32_t *page, uint32_t first) {
    for (uint32_t i = 0; i < Words; ++i)
        if (page[i] != first + i) throw std::runtime_error("URMA KV page contents differ");
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    const auto group = wse::init_group(args, 0);
    const auto rank = group.rank();
    const auto &tensor = *reinterpret_cast<const Tensor *>(args[0]);
    auto *pool = reinterpret_cast<uint32_t *>(tensor.buffer.addr) + tensor.start_offset;
    const uint32_t device = group.member(3).device_id, peer = args[2], rounds = args[3];
    const wse::UrmaWindow local{device, 2, 1, 1, wse::UrmaMemory::Global};
    const wse::UrmaWindow remote{peer, 2, 1, 1, wse::UrmaMemory::Global};
    const wse::UrmaWindow notice{device, 2, 2, 1}, peer_notice{peer, 2, 2, 1};
    auto complete = [&](wse::UrmaEvent event) {
        wse::urma_wait(args, event);
        wse::urma_release(args, event);
    };
    auto signal = [&](uint32_t epoch) {
        complete(wse::urma_submit(args, {local, remote, 0, 0, 0, 0, 0, 0, peer_notice, 0, epoch}));
    };
    auto pull = [&](uint32_t slot) {
        return wse::urma_submit(
            args, {remote,
                   local,
                   Pages[slot] * PageBytes,
                   slot * PageBytes,
                   1,
                   PageBytes,
                   0,
                   0,
                   {},
                   0,
                   0,
                   wse::UrmaOperation::Read}
        );
    };

    for (uint32_t epoch = 1; epoch <= rounds; ++epoch) {
        const uint32_t echo = epoch % 3;
        if (device < peer) {
            if (rank < 3) {
                const auto page = Pages[rank];
                for (uint32_t i = 0; i < Words; ++i)
                    pool[page * Words + i] = first_word(epoch, page) + i;
            }
            group.sync();
            if (rank == 3) {
                signal(epoch);
                wse::urma_wait_notify(args, notice, 0, epoch);
                check_page(pool + EchoPage * Words, first_word(epoch, Pages[echo]));
            }
            // No producer reuses a page until the remote ACK.
            group.sync();
        } else {
            if (rank == 3) {
                wse::urma_wait_notify(args, notice, 0, epoch);
                const auto first = pull(0);
                complete(pull(1));
                complete(first);
                complete(pull(2));
            }
            group.sync();
            if (rank < 3) check_page(pool + rank * Words, first_word(epoch, Pages[rank]));
            group.sync();
            if (rank == 3) {
                // The same GM window serves as Pull destination and Write source.
                complete(
                    wse::urma_submit(args, {local, remote, echo * PageBytes, EchoPage * PageBytes, 1, PageBytes, 0, 0})
                );
                signal(epoch);
            }
        }
    }
}
