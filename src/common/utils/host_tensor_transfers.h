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

#include <bitset>

#include "task_interface/task_args.h"

// Both argument arrays retain the caller's tensor indices. Only direction
// decisions must survive a change to the registered callable before delivery.
// The run owns the accepted descriptors and the runtime owns the bound ones.
struct HostTensorTransfers {
    const ChipStorageTaskArgs *args{nullptr};
    std::bitset<CHIP_MAX_TENSOR_ARGS> inputs;
    std::bitset<CHIP_MAX_TENSOR_ARGS> outputs;

    void bind(const ChipStorageTaskArgs &accepted, const ArgDirection *signature, int count) {
        *this = {};
        for (int i = 0; i < accepted.tensor_count(); ++i) {
            const auto &tensor = accepted.tensor(i);
            if (tensor.transfer != TensorTransfer::H2D || tensor.nbytes() == 0) continue;
            const auto direction = signature && i < count ? signature[i] : ArgDirection::INOUT;
            args = &accepted;
            inputs[i] = direction != ArgDirection::OUT;
            outputs[i] = direction != ArgDirection::IN && tensor.buffer.addr != 0;
        }
    }
};
