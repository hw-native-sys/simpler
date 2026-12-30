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
#include <wse/tstore_with_notify.h>
#include <string_view>
#include "tensor.h"

extern "C" void kernel_entry(int64_t *args) {
    constexpr unsigned Bytes = 16;
    const auto sa = wse::bind_sa(args);
    const auto key = get_kernel_sync_region(args).at(0, 8, 8);
    if (args[1] == 0) {
        // Any extra notification would overflow. An undercount leaves the wait unsatisfied.
        sa.init(key, UINT32_MAX - Bytes);
        return;
    }
    if (args[1] == 2) {
        sa.subscribe(key, UINT32_MAX, 0);
        sa.wait(0);
        return;
    }

    auto *dst = reinterpret_cast<uint8_t *>(reinterpret_cast<const Tensor *>(args[0])->buffer.addr);
    alignas(64) uint8_t packed[Bytes];
    for (unsigned i = 0; i < Bytes; ++i)
        packed[i] = ((15 - i) << 4) | i;

    // Even with an even width, the FP4 backend reads the destination for each nibble.
    using FP4 = __fp4_e2m1x2;
    using Nibbles = pto::global_tensor<FP4, pto::RowMajor<1, 2 * Bytes>>;
    Nibbles src4(reinterpret_cast<FP4 *>(packed)), dst4(reinterpret_cast<FP4 *>(dst));
    pto::VecTileM16<FP4, 1, 2 * Bytes> tile4;
    pto::TLOAD(tile4, src4);
    try {
        pto::TSTORE_WITH_NOTIFY(dst4, tile4, key, sa);
        throw std::runtime_error("WSE accepted a remote FP4 store");
    } catch (const std::invalid_argument &error) {
        if (std::string_view(error.what()).find("whole-byte") == std::string_view::npos) throw;
    }

    // Use a different slot so the host can still inspect the rejected destination.
    using BytesView = pto::global_tensor<uint8_t, pto::RowMajor<1, Bytes>>;
    BytesView src8(packed), dst8(dst + Bytes);
    pto::VecTileM16<uint8_t, 1, Bytes> tile8;
    pto::TLOAD(tile8, src8);
    pto::TSTORE_WITH_NOTIFY(dst8, tile8, key, sa);
}
