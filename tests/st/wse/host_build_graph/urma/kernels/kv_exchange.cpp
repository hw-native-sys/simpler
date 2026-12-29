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
#include "urma_test_utils.h"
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
    const uint32_t device = args[2], peer = args[3], rounds = args[4];
    const uint32_t peer_rank = args[5];
    const uint64_t remote = args[6], peer_notice = args[7];
    const uint64_t local = args[8], notice = args[9];
    auto signal = [&](uint32_t epoch) {
        urma_test::complete(args, wse::urma_submit(args, {local, remote, peer_rank, 0, 0, 0, 0, peer_notice, epoch}));
    };
    auto pull = [&](uint32_t slot) {
        return wse::urma_read(args, peer_rank, remote + Pages[slot] * PageBytes, local + slot * PageBytes, PageBytes);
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
                wse::urma_wait_notify(args, notice, epoch);
                check_page(pool + EchoPage * Words, first_word(epoch, Pages[echo]));
            }
            group.sync();
        } else {
            if (rank == 3) {
                wse::urma_wait_notify(args, notice, epoch);
                const auto first = pull(0);
                urma_test::complete(args, pull(1));
                urma_test::complete(args, first);
                urma_test::complete(args, pull(2));
            }
            group.sync();
            if (rank < 3) check_page(pool + rank * Words, first_word(epoch, Pages[rank]));
            group.sync();
            if (rank == 3) {
                urma_test::complete(
                    args,
                    wse::urma_write(args, local + echo * PageBytes, peer_rank, remote + EchoPage * PageBytes, PageBytes)
                );
                signal(epoch);
            }
        }
    }
}
