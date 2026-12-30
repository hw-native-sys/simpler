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
#include "wse/urma.h"

extern "C" void kernel_entry(int64_t *args) {
    const auto &data = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &counter = *reinterpret_cast<const Tensor *>(args[1]);
    const bool receiver = args[2], read = args[3];
    const uint64_t bytes = args[4];
    if (receiver != read) {
        if (receiver) wse::urma_wait_notify(args, wse::urma_subscribe(args, counter, bytes));
        return;
    }

    const auto peer = wse::urma_peer_arg(args, 5);
    const auto notify = read ? wse::urma_tensor(args, counter) : wse::urma_peer_arg(args, 9);
    wse::UrmaEvent event;
    if (data.is_contiguous) {
        const auto remote = wse::urma_offset(peer, 8, bytes);
        event = read ? wse::urma_read(args, data, remote, bytes, notify) :
                       wse::urma_write(args, remote, data, bytes, notify);
    } else {
        const auto local = wse::urma_tensor(args, data);
        const auto &src = read ? peer : local;
        const auto &dst = read ? local : peer;
        event = wse::urma_submit(
            args, wse::UrmaTensorTransfer{
                      dst, src, 3, 16, src.layout.strides[0], dst.layout.strides[0], notify,
                      read ? wse::UrmaOperation::Read : wse::UrmaOperation::Write
                  }
        );
    }
    wse::urma_wait_source(args, event);
}
