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
#include <pto/pto-inst.hpp>

namespace dsv41 {
// Each PE publishes its local tile with a singleton TMOV. Mask bit (8 >> k)
// selects PE k for slot k. A PE completes all four reads only after all four
// members have published.
// The payload stays in shared tile registers and does not pass through SRAM.
template <class Local>
__attribute__((always_inline)) inline void
relay_core4(Local &from0, Local &from1, Local &from2, Local &from3, Local &local) {
    pto::SharedTile<Local> s0, s1, s2, s3;
    pto::TMOV<8>(s0, local);
    pto::TMOV<4>(s1, local);
    pto::TMOV<2>(s2, local);
    pto::TMOV<1>(s3, local);
    pto::TMOV(from0, s0);
    pto::TMOV(from1, s1);
    pto::TMOV(from2, s2);
    pto::TMOV(from3, s3);
}

// The compressor folds FP32 partials in increasing PE order.
template <class Local>
__attribute__((always_inline)) inline void sum_core4_ordered(Local &sum, Local &local) {
    Local s0, s1, s2, s3, s01, s012;
    relay_core4(s0, s1, s2, s3, local);
    pto::TADD(s01, s0, s1);
    pto::TADD(s012, s01, s2);
    pto::TADD(sum, s012, s3);
}
}  // namespace dsv41
