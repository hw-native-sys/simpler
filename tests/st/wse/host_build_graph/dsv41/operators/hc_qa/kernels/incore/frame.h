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
#include <algorithm>
#include <array>
#include "mix_ops.h"
#include "../../../../common/mx_quant.h"

#include <wse/collective.h>
#include <wse/group.h>
#include <wse/pipe_sync.h>
#include "tensor.h"
#include "intrinsic.h"
#include "../../../../common/linx_core_context.h"
#include "../orchestration/layout.h"

#include "../../../../common/mx_tile.h"

namespace layout = dsv41::hc_qa::layout;
using namespace pto;
using BF = __bf16;
using F8 = __fp8_e4m3;
using E8 = __fp8_e8m0;
template <class T, int C>
using Vector = VecTileM16<T, 1, C>;
template <class T, int C>
using Memory = global_tensor<T, RowMajor<1, C>>;

template <class T>
T *at(uint8_t *local, uint64_t offset) {
    return reinterpret_cast<T *>(local + offset);
}

static constexpr unsigned FrontMembers = 80;
static constexpr unsigned HiddenShard = 5120 / FrontMembers;
static constexpr unsigned PanelK = 128;

inline void synchronize_inputs(const wse::Group &group) {
    pipe_sync();
    group.sync();
}

inline const Tensor &tensor(int64_t arg) { return *reinterpret_cast<const Tensor *>(arg); }

inline uint8_t *address(int64_t arg) {
    const auto &t = tensor(arg);
    return reinterpret_cast<uint8_t *>(t.buffer.addr) + t.start_offset;
}
