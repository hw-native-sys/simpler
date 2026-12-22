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
#include <wse/group.h>
#include <wse/pipe_sync.h>
#include <stdexcept>
#include "tensor.h"

namespace {
float *data(int64_t descriptor) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(descriptor);
    return reinterpret_cast<float *>(tensor.buffer.addr) + tensor.start_offset;
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    const uint32_t role = args[2], use = args[3], rank = args[4];
    auto group = wse::init_group(args, args[5]);
    const auto member = group.member(group.rank());
    if (group.rank() != rank || group.size() != 8 || get_core_id() != (role ? 6 : 2) || get_pe_id() != (role ? 3 : 1) ||
        pto::get_thread_idx() != uint32_t(get_pe_id()) || member.core_id != uint32_t(get_core_id()) ||
        member.pe_id != uint32_t(get_pe_id()))
        throw std::runtime_error("PTO handoff physical PE or ordered Group binding mismatch");
    auto *source = data(args[0]) + (role ? 0 : use * 1024);
    auto *destination = data(args[1]) + (role ? use * 1024 : 0);
    if (role) group.sync();
    pto::VecTileM32<float, 32, 32> values;
    pto::global_tensor<float, pto::RowMajor<32, 32>> input(source), output(destination);
    pto::TLOAD(values, input);
    pto::TSTORE(output, values);
    pipe_sync();
    if (!role) group.sync();
    group.sync();
}
