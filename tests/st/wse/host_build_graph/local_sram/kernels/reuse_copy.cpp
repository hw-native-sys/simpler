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
#include <pto/pto-inst.hpp>
#include <wse/pipe_sync.h>
#include "intrinsic.h"
#include "tensor.h"
#include <poll.h>
#include <unistd.h>
#include <ctime>
#include <stdexcept>

namespace {
struct Record {
    uint32_t phase, stage;
    uint64_t ns;
};
static_assert(sizeof(Record) == 16);
void report(int fd, uint32_t phase, uint32_t stage) {
    timespec now{};
    if (clock_gettime(CLOCK_MONOTONIC, &now)) throw std::runtime_error("event clock failed");
    Record event{phase, stage, uint64_t(now.tv_sec) * 1000000000 + uint64_t(now.tv_nsec)};
    if (write(fd, &event, sizeof(event)) != sizeof(event)) throw std::runtime_error("event pipe failed");
}
}  // namespace
extern "C" void kernel_entry(int64_t *args) {
    if (pto::get_thread_idx() != 0) throw std::runtime_error("unexpected PE");
    report(int(args[2]), 1, uint32_t(args[4]));
    pollfd gate{int(args[3]), POLLIN, 0};
    char token;
    if (poll(&gate, 1, 30000) != 1 || read(gate.fd, &token, 1) != 1) throw std::runtime_error("copy gate timed out");
    const auto &source = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &target = *reinterpret_cast<const Tensor *>(args[1]);
    pto::global_tensor<float, pto::RowMajor<1, 128>> from(
        reinterpret_cast<float *>(source.buffer.addr) + source.start_offset
    );
    pto::global_tensor<float, pto::RowMajor<1, 128>> to(
        reinterpret_cast<float *>(target.buffer.addr) + target.start_offset
    );
    pto::Tile<pto::Location::Vec, float, 1, 128> value;
    pto::TLOAD(value, from);
    pto::TSTORE(to, value);
    if (args[5]) {
        pto::global_tensor<float, pto::RowMajor<1, 128>> inbox(reinterpret_cast<float *>(args[5]));
        pto::TSTORE(inbox, value);
    }
    pipe_sync();
    report(int(args[2]), 2, uint32_t(args[4]));
}
