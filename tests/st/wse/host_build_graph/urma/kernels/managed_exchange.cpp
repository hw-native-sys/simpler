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
#include "urma_test_utils.h"

extern "C" void kernel_entry(int64_t *args) {
    const uint32_t device = args[4], peer = args[5], mode = args[6], peer_rank = args[7];
    const uint64_t remote = args[8], peer_notice = args[9];
    const uint64_t local_src = args[10], local_dst = args[mode == 2 ? 10 : 11];
    const uint64_t local_notice = args[12];
    const bool pull = mode == 2 || mode == 6 || mode == 10;
    if (pull && device < peer) return;
    if (!pull && device > peer) {
        if (mode == 0 || mode == 7 || mode == 9) wse::urma_wait_notify(args, local_notice, 1);
        return;
    }
    const auto event = wse::urma_submit(
        args, {pull ? remote : local_src, pull ? local_dst : remote, peer_rank, mode == 7 ? 2u : 1u,
               mode == 7 ? 16u :
               mode == 5 ? 36u :
                           32u,
               mode == 7 ? 24u : 0u, mode == 7 ? 16u : 0u, pull ? local_notice : peer_notice, 1,
               pull ? wse::UrmaOperation::Read : wse::UrmaOperation::Write}
    );
    urma_test::complete(args, event);
}
