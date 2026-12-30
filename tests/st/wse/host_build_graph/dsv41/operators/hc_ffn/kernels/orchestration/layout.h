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
namespace layout {
constexpr unsigned FN = 0;
constexpr unsigned SCALE = 32768;
constexpr unsigned BIAS = 32832;
constexpr unsigned GAMMA = 32960;
constexpr unsigned Z = 33088;
constexpr unsigned FFN_COEFF = Z + 4096;
constexpr unsigned NORM = FFN_COEFF + 768;
constexpr unsigned IO_BYTES = NORM + 1024;

constexpr unsigned STATISTICS = 64;  // The first cache line holds the deployment marker.
constexpr unsigned ACTIVATION_BYTES[] = {4096, 1024, 768};
constexpr unsigned RESIDUAL = STATISTICS + 1024;
constexpr unsigned ATTENTION = RESIDUAL + ACTIVATION_BYTES[0];
constexpr unsigned COEFF = ATTENTION + ACTIVATION_BYTES[1];
constexpr unsigned ACTIVATION_OFFSETS[] = {RESIDUAL, ATTENTION, COEFF};
constexpr unsigned WORK = COEFF + ACTIVATION_BYTES[2];
constexpr unsigned PRE_NORM = WORK + 2048;
constexpr unsigned TABLE = PRE_NORM + 1024;
constexpr unsigned RANKS = 80;
constexpr unsigned PAYLOAD = 8 * 32 * sizeof(double);
constexpr auto REQ = wse::uniform_requirements(RANKS, PAYLOAD, wse::allreduce_requirements<double>);
constexpr unsigned ALIGNMENT = 64;
constexpr unsigned TABLE_BYTES = sizeof(wse::CollectiveGroup<RANKS>) + RANKS * sizeof(wse::CollectiveBuffer);
constexpr unsigned PARTIAL = TABLE + (TABLE_BYTES + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT;
constexpr unsigned TOTAL = PARTIAL + PAYLOAD;
constexpr unsigned SCRATCH = TOTAL + PAYLOAD;
constexpr unsigned SCRATCH_STRIDE = (REQ.scratch_bytes + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT;
constexpr unsigned NOTIFY = SCRATCH + SCRATCH_STRIDE;
constexpr unsigned COUNTERS = REQ.counter_count;
constexpr unsigned READY = 0;
constexpr unsigned END = NOTIFY + wse::collective_counter_bytes(COUNTERS);
constexpr unsigned EXCHANGE = (END + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT;
constexpr unsigned EXCHANGE_BYTES = 64;
constexpr unsigned REQUIRED = EXCHANGE + EXCHANGE_BYTES;
static_assert(ALIGNMENT % REQ.alignment == 0 && SCRATCH % ALIGNMENT == 0 && PAYLOAD % ALIGNMENT == 0);

constexpr wse::CollectiveBuffer buffer(uint32_t base) {
    return {base + PARTIAL, PAYLOAD, base + TOTAL, PAYLOAD, base + SCRATCH, SCRATCH_STRIDE, base + NOTIFY, COUNTERS};
}
static_assert(Z == 33088 && FFN_COEFF == 37184 && NORM == 37952 && IO_BYTES == 38976);
}  // namespace layout
