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
#include <wse/dma.h>
#include <stdexcept>
#include "intrinsic.h"
#include "tensor.h"

extern "C" void kernel_entry(int64_t *args) {
    const auto pe = pto::get_thread_idx();
    auto pointer = [&](unsigned i) {
        const auto &tensor = *reinterpret_cast<const Tensor *>(args[i]);
        return reinterpret_cast<float *>(tensor.buffer.addr) + tensor.start_offset;
    };
    const auto &record = *reinterpret_cast<const Tensor *>(args[5]);
    auto *observed = reinterpret_cast<uint64_t *>(record.buffer.addr) + record.start_offset + pe * 8;
    auto *notify = reinterpret_cast<uint32_t *>(get_kernel_sync_region(args).at(
        (get_core_id() * 4 + pe) * sizeof(uint32_t), sizeof(uint32_t), alignof(uint32_t)
    ));
    observed[4] = reinterpret_cast<uint64_t>(pointer(4));
    observed[5] = get_core_id();
    observed[6] = pe;
    for (unsigned source = 0; source < 4; ++source) {
        auto *input = pointer(source) + pe * 128;
        auto *output = pointer(4) + (source * 4 + pe) * 160;
        const auto notice = static_cast<uint32_t>(args[6] * 4 + source + 1);
        const wse::DmaTransfer transfer{
            reinterpret_cast<uint64_t>(output),
            reinterpret_cast<uint64_t>(input),
            4,
            128,
            128,
            160,
            reinterpret_cast<uint64_t>(notify),
            notice
        };
        const auto event = wse::dma_submit(args, transfer);
        wse::dma_wait(args, event);
        if (!wse::dma_test(args, event) || __atomic_load_n(notify, __ATOMIC_ACQUIRE) != notice)
            throw std::runtime_error("DMA completion or local notification differs");
        wse::dma_release(args, event);
        pto::global_tensor<float, pto::RowMajor<4, 32, 40>> result(output);
        pto::Tile<pto::Location::Vec, float, 4, 32> values, consumed;
        pto::TLOAD(values, result);
        pto::TADDS(consumed, values, 0.5f);
        pto::TSTORE(result, consumed);
        observed[source] = reinterpret_cast<uint64_t>(pointer(source));
        observed[7] = __atomic_load_n(notify, __ATOMIC_ACQUIRE);
    }
}
