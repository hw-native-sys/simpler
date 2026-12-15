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
#include "tensor.h"
#include "intrinsic.h"
#include "rows.h"
#include "segments.cpp"
#include "../peer.h"

namespace exchange::native {
inline uint8_t *bytes(int64_t argument) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(argument);
    return reinterpret_cast<uint8_t *>(tensor.buffer.addr) + tensor.start_offset;
}
}  // namespace exchange::native
extern "C" void kernel_entry(int64_t *args) {
    auto *local = exchange::native::bytes(args[0]);
    auto *destination = exchange::native::bytes(args[1]);
    const auto *endpoints = reinterpret_cast<const peer::Endpoint *>(exchange::native::bytes(args[2]));
    const auto *config = reinterpret_cast<const uint32_t *>(exchange::native::bytes(args[3]));
    auto *observations = reinterpret_cast<peer::RouteObservation *>(exchange::native::bytes(args[4]));
    const unsigned pe = get_pe_id(), phase = args[5], device = args[6], barriers = args[7], group_base = args[8];
    if (phase == 0) {
        const uint64_t length = config[4];
        const auto first = length * pe / 4, last = length * (pe + 1) / 4;
        peer::copy_bytes(destination + first, local + first, last - first);
        pipe_sync();
        return;
    }
    auto consume = [&](const wse::Group *barrier) {
        if (config[0] == 3) {
            peer_regions::Group group{
                local,     config[2],
                config[1], config[7],
                device,    reinterpret_cast<const peer_regions::Region *>(exchange::native::bytes(args[2])),
                barrier,   reinterpret_cast<peer_regions::Observation *>(exchange::native::bytes(args[4]))
            };
            // A reusable plan reports the bytes read during this invocation.
            auto *records = group.observations + pe * group.region_count;
            constexpr unsigned bytes = sizeof(peer_regions::Observation);
            pto::VecTileM16<uint8_t, 1, bytes> zero;
            pto::TEXPANDS(zero, uint8_t(0));
            for (unsigned i = 0; i < group.region_count; ++i) {
                pto::global_tensor<uint8_t, pto::RowMajor<1, bytes>> out(reinterpret_cast<uint8_t *>(records + i));
                pto::TSTORE(out, zero);
            }
            exchange::gather_segments(
                group, pe, reinterpret_cast<const exchange::Segment *>(config + 8), config[4], destination
            );
            return;
        }
        auto group = peer::mixed_group(local, config[7], config[2], config[1], endpoints, device, barrier);
        group.observations = observations + uint64_t(pe) * config[1];
        if (config[0] == 1)
            exchange::gather_rows(
                group, pe, config[3], config + 8, local, destination, static_cast<int32_t>(config[5]), config[6]
            );
        else if (config[0] == 2)
            exchange::gather_segments(
                group, pe, reinterpret_cast<const exchange::Segment *>(config + 8), config[4], destination
            );
        else __builtin_trap();
    };
    if (barriers) {
        auto barrier = wse::init_group(args, group_base + pe);
        consume(&barrier);
    } else consume(nullptr);
}
