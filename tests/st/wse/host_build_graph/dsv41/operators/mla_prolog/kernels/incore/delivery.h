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
#pragma once
#include <array>
#include <wse/collective.h>
#include <wse/pipe_sync.h>
#include "../../../../common/collective_group.h"
#include "../../../../common/exchange/rows.h"
#include "intrinsic.h"
#include "tensor.h"

inline uint8_t *mla_address(int64_t value) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(value);
    return reinterpret_cast<uint8_t *>(tensor.buffer.addr) + tensor.start_offset * get_element_size(tensor.dtype);
}

template <unsigned N>
inline void mla_exchange(int64_t *args) {
    const auto &plan_tensor = *reinterpret_cast<const Tensor *>(args[1]);
    auto *plan = reinterpret_cast<uint8_t *>(plan_tensor.buffer.addr) +
                 plan_tensor.start_offset * get_element_size(plan_tensor.dtype);
    const auto group = wse::init_group(args, args[3]);
    pipe_sync();
    group.sync();
    if (get_pe_id() == 0) {
        static constexpr auto indices = [] {
            std::array<uint32_t, N> ranks{};
            for (unsigned i = 0; i < N; ++i)
                ranks[i] = 4 * i;
            return ranks;
        }();
        const auto *words = reinterpret_cast<const uint32_t *>(plan);
        const auto *sends = reinterpret_cast<const wse::AllToAllVSend *>(words + 3);
        wse::alltoallv(args, dsv41::collective_group(group, indices), sends, words[0], {words[1], words[2]});
    }
    pipe_sync();
}
