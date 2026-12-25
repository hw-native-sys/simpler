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
#include "tensor.h"
#include <stdexcept>

namespace {
constexpr unsigned Words = 4096;
constexpr unsigned Payload = 1024;  // One 4 KiB page.
constexpr unsigned Bytes = sizeof(uint32_t);

const uint32_t *data(int64_t arg) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(arg);
    return reinterpret_cast<const uint32_t *>(tensor.buffer.addr) + tensor.start_offset;
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    using wse::UrmaOperation;
    const uint32_t device = args[5], peer = args[6], epoch = args[7];
    if (device == peer) return;
    const uint32_t peer_rank = args[8];
    const bool linear = epoch == 1;
    const unsigned src_stride = linear ? Payload : 1536, dst_stride = linear ? Payload : 2048;
    const uint64_t local_ready = args[18];
    const uint64_t peer_ready = args[13];
    for (unsigned from = 0; from < 2; ++from) {
        for (unsigned to = 0; to < 2; ++to) {
            const unsigned step = 2 * from + to;
            const uint64_t local_src = args[14 + from], local_dst = args[16 + to];
            const uint64_t peer_src = args[9 + from], peer_dst = args[11 + to];
            const unsigned push = step * Words, pull = (4 + step) * Words;
            const auto write_dst = peer_dst + push * Bytes, read_dst = local_dst + pull * Bytes;
            const auto write_notify = peer_ready + step * Bytes, read_notify = local_ready + (4 + step) * Bytes;
            const auto read_src = peer_src + Payload * Bytes;
            const auto write =
                linear ? wse::urma_write(args, write_dst, local_src, peer_rank, 2 * Payload * Bytes, write_notify) :
                         wse::urma_submit(
                             args, {write_dst, local_src, 2, Payload * Bytes, src_stride * Bytes, dst_stride * Bytes,
                                    write_notify, peer_rank}
                         );
            const auto read =
                linear ? wse::urma_read(args, read_dst, read_src, peer_rank, 2 * Payload * Bytes, read_notify) :
                         wse::urma_submit(
                             args, {read_dst, read_src, 2, Payload * Bytes, src_stride * Bytes, dst_stride * Bytes,
                                    read_notify, peer_rank, UrmaOperation::Read}
                         );
            wse::urma_wait_source(args, read);
            wse::urma_wait_source(args, write);
            const auto *dst = data(args[2 + to]);
            for (const unsigned offset : {push, pull}) {
                wse::urma_wait_notify(
                    args, wse::urma_subscribe(args, local_ready + (offset / Words) * Bytes, 2 * Payload * Bytes)
                );
                const auto start = epoch * 1000000 + peer * 1000 + from * 100 + (offset == pull ? Payload : 0);
                for (unsigned row = 0; row < 2; ++row)
                    for (unsigned i = 0; i < Payload; ++i)
                        if (dst[offset + row * dst_stride + i] != start + row * src_stride + i)
                            throw std::runtime_error("URMA GM or SRAM payload not visible at Notify");
            }
        }
    }
}
