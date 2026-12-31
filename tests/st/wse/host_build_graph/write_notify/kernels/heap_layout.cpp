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
#include <vector>
#include "orchestration_api.h"

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 4}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    rt_wse_bind_sram(3);
    const auto local = [](uint32_t bytes) {
        return rt_wse_tensor(0, TensorCreateInfo(&bytes, 1, DataType::UINT8));
    };
    const auto copy = [](const auto &src, const auto &dst, const TaskId *after = nullptr) {
        CoreTaskArgs op;
        op.add_input(src);
        op.add_output(dst);
        if (after) op.set_dependencies(after, 1);
        return rt_submit_wse_task(0, op, {.placement = {{0}}}).task_id();
    };
    const auto &source = args.tensor(0).ref();
    const bool mixed = args.tensor(1).ref().nbytes() == 384;
    if (mixed || source.nbytes() == 1152) {
        const auto tmp = local(source.nbytes());
        copy(source, tmp);
        const uint32_t sizes[] = {2560, 1536, 1024, 1024, 1024, 1024};
        const int parts = mixed ? 3 : 1;
        const int bytes = mixed ? 128 : 512;
        for (int i = 0; i < 2 * parts; ++i) {
            const auto slot = local(mixed ? sizes[i] : bytes).slice(0, 0, bytes);
            copy(tmp.slice(0, i * bytes, (i + 1) * bytes), slot);
            const auto start = i % parts * bytes;
            const auto dst = args.tensor(1 + i / parts).ref().slice(0, start, start + bytes);
            copy(slot, dst);
        }
        return;
    }
    // D spans A and C. C spans B. The two chains have no cross-chain wait.
    const auto a = local(1024), b = local(768), c = local(512), d = local(256);
    const auto &out = args.tensor(2).ref();
    // Eight long-lived buffers occupy the highest addresses in the larger graph.
    std::vector<simpler::hbg::Tensor> live;
    TaskId ready;
    if (out.nbytes() == 1024) {
        for (int i = 0; i < 8; ++i) {
            live.push_back(local(64));
            ready = copy(source.slice(0, i * 64, i * 64 + 64), live.back(), i ? &ready : nullptr);
        }
    }
    const auto *start = live.empty() ? nullptr : &ready;
    copy(source.slice(0, 0, 256), d, start);
    const auto first = copy(source, a, start);
    copy(source.slice(0, 512, 1024), c, &first);
    const auto read = copy(d, args.tensor(1).ref());
    const auto write = copy(source.slice(0, 0, 768), b, &read);
    const auto last = copy(c, out.slice(0, out.nbytes() - 512, out.nbytes()));
    for (size_t i = 0; i < live.size(); ++i)
        copy(live[i], out.slice(0, i * 64, i * 64 + 64), (i % 2) ? &last : &write);
}
