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
#include "orchestration_api.h"
#include <algorithm>

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 9}; }
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const auto rank = args.scalar<unsigned>(0), order = args.scalar<unsigned>(1);
    const auto count = args.scalar<unsigned>(2), late = args.scalar<unsigned>(3);
    if ((count != 1 && count != 4) || rank >= count)
        throw std::invalid_argument("producer-consumer requires one or four Devices and a valid rank");
    std::vector<uint32_t> devices;
    for (unsigned i = 0; i < count; ++i)
        devices.push_back((order >> (4 * i)) & 15);
    if (devices[rank] != rt_wse_device_id()) throw std::invalid_argument("producer-consumer Device binding differs");
    for (const auto device : devices)
        if (device / 4 != devices.front() / 4) throw std::invalid_argument("payload requires a shared GM domain");
    auto unique = devices;
    std::sort(unique.begin(), unique.end());
    if (std::adjacent_find(unique.begin(), unique.end()) != unique.end())
        throw std::invalid_argument("duplicate producer-consumer Device");
    WseCounterSpec spec{.device_ids = devices, .wait_timeout_ms = 15000};
    auto ready = rt_alloc_wse_counter("handoff/ready", spec);
    auto consumed = rt_alloc_wse_counter("handoff/consumed", spec);
    auto others = rt_alloc_wse_counter("handoff/other_consumers", spec);

    CoreTaskArgs producer;
    producer.add_input(args.tensor(0).ref());
    // These shared buffers are ordered by ready/consumed, not whole-task completion.
    producer.add_no_dep(args.tensor(1).ref(), args.tensor(2).ref());
    producer.add_scalar(rank, count);
    WseLaunchSpec produce;
    produce.placement = {{2, {1}}};
    produce.counters = {ready, consumed};
    rt_submit_wse_task(0, producer, produce);

    CoreTaskArgs consumer;
    consumer.add_no_dep(args.tensor(1).ref(), args.tensor(2).ref());
    consumer.add_output(args.tensor(3).ref(), args.tensor(4).ref());
    consumer.add_scalar(rank, count, order, late);
    WseLaunchSpec consume;
    consume.placement = {{6, {3}}};
    consume.counters = {ready, consumed, others};
    rt_submit_wse_task(1, consumer, consume);
}
