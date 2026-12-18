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

#include "device_start_gate.cpp"

int main() {
    gate = std::make_unique<Gate>();
    gate->rank = gate->device = 0;
    gate->ranks = 2;
    NativeRunDescriptor descriptor{};
    for (int step : {0, 1}) {
        if (simpler_prepare_run(nullptr, nullptr, step, nullptr, nullptr, &descriptor)) return 1;
        ++gate->epoch;
    }
}
