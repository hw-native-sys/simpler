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
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "sram_args.h"
#include "peer.h"

namespace tensor_transfer {
struct ObservationHeader {
    uint64_t source_sram, extent;
    uint32_t source_device, source_core, consumer_device, phase;
};
static_assert(sizeof(ObservationHeader) == 32);

uint8_t *bytes(const Tensor &tensor) {
    if (tensor.ndims != 1 || tensor.dtype != DataType::UINT8 || tensor.strides[0] != 1 || !tensor.shapes[0] ||
        tensor.start_offset > tensor.buffer.size || tensor.shapes[0] > tensor.buffer.size - tensor.start_offset)
        __builtin_trap();
    return reinterpret_cast<uint8_t *>(tensor.buffer.addr) + tensor.start_offset;
}
void copy_span(uint8_t *destination, const uint8_t *source, uint64_t length, unsigned pe) {
    const auto first = length * pe / 4, last = length * (pe + 1) / 4;
    peer::copy_bytes(destination + first, source + first, last - first);
    pipe_sync();
}
}  // namespace tensor_transfer

extern "C" void kernel_entry(int64_t *args) {
    const auto &source = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &target = *reinterpret_cast<const Tensor *>(args[1]);
    auto *src = tensor_transfer::bytes(source), *dst = tensor_transfer::bytes(target);
    const auto &diagnostic = *reinterpret_cast<const Tensor *>(args[2]);
    auto *metadata = tensor_transfer::bytes(diagnostic);
    const auto &header = *reinterpret_cast<const tensor_transfer::ObservationHeader *>(metadata);
    const unsigned phase = args[3];
    if (phase > 1 || source.shapes[0] != target.shapes[0] || diagnostic.shapes[0] != 256 || header.phase != phase ||
        header.extent != source.shapes[0])
        __builtin_trap();
    wse::SramView local;
    if (!wse::make_sram_view(args, phase == 0 ? source : target, local, get_core_id(args))) __builtin_trap();
    const auto pe = static_cast<unsigned>(get_pe_id(args));
    tensor_transfer::copy_span(dst, src, source.shapes[0], pe);
    const uint64_t first = source.shapes[0] * pe / 4, last = source.shapes[0] * (pe + 1) / 4;
    auto *records = reinterpret_cast<peer::RouteObservation *>(metadata + sizeof(tensor_transfer::ObservationHeader));
    // Each PE owns one metadata record; application movement remains PTO-only.
    records[pe] = {
        header.source_sram,
        header.extent,
        first,
        reinterpret_cast<uint64_t>(src) + first,
        last - first,
        header.source_device,
        header.source_core,
        header.consumer_device,
        phase == 1 && header.source_device != header.consumer_device
    };
    pipe_sync();
}
