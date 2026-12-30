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
#include "../../kernels/incore/kernel.h"

namespace tensor_transfer {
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
    const unsigned phase = args[2];
    if (phase > 1 || !source.shapes[0] || source.shapes[0] != target.shapes[0]) __builtin_trap();
    wse::SramView local;
    // Direct copies and publication read local SRAM. A granted GM import writes local SRAM.
    const auto core = get_core_id(args);
    if (!wse::make_sram_view(args, source, local, core) && (!phase || !wse::make_sram_view(args, target, local, core)))
        __builtin_trap();
    tensor_transfer::copy_span(dst, src, source.shapes[0], static_cast<unsigned>(get_pe_id(args)));
}
