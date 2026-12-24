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

#include "host_build_graph/host/graph_recorder_pool.h"
#include "utils/retained_temp_transfer.h"
extern "C" bool test_recorder_prewarm() { return graph_recorder_prewarm(); }
extern "C" bool test_recorder_start(void (*body)(void *), void *argument) {
    static GraphTaskArgs args;
    return graph_recorder_pool().start(args, [=](const GraphTaskArgs &) {
        body(argument);
    });
}
extern "C" void test_recorder_wait() { graph_recorder_pool().wait(); }
extern "C" void test_recorder_shutdown() { graph_recorder_pool().shutdown(); }
extern "C" bool test_transfer_parallel_copy() {
    constexpr size_t kChunk = simpler::host_transfer::kParallelCopyMinBytes + 127u;
    std::vector<uint8_t> src0(kChunk, 0x5Au);
    std::vector<uint8_t> src1(kChunk, 0xA5u);
    std::vector<uint8_t> dst0(kChunk, 0x00u);
    std::vector<uint8_t> dst1(kChunk, 0x00u);
    const simpler::host_transfer::detail::CopySegment segments[] = {
        {dst0.data(), src0.data(), kChunk},
        {dst1.data(), src1.data(), kChunk},
    };
    simpler::host_transfer::detail::parallel_copy_segments(segments, 2u, 2u * kChunk);
    return dst0 == src0 && dst1 == src1;
}
extern "C" size_t test_transfer_copy_worker_count() noexcept {
    return simpler::host_transfer::detail::g_transfer_copy_pool.worker_count_for_test();
}
extern "C" size_t test_transfer_copy_hardware_concurrency() noexcept {
    return simpler::host_transfer::detail::copy_hardware_concurrency();
}
