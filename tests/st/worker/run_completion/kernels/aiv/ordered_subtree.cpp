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
#include <fcntl.h>
#include <poll.h>
#include <unistd.h>

#include <cstdint>
#include <string>

#include "tensor.h"  // NOLINT(build/include_subdir)

namespace {
bool wait_for_release(const std::string &directory, int32_t step) {
    int release = open((directory + "/release" + std::to_string(step)).c_str(), O_RDONLY | O_NONBLOCK);
    if (release < 0) return false;
    struct pollfd gate = {release, POLLIN, 0};
    char token = 0;
    bool received = poll(&gate, 1, 120000) == 1 && read(release, &token, 1) == 1 && token == 'R';
    close(release);
    return received;
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    const auto &input = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &control = *reinterpret_cast<const Tensor *>(args[1]);
    const auto &output = *reinterpret_cast<const Tensor *>(args[2]);
    auto *src = reinterpret_cast<const int32_t *>(input.buffer.addr) + input.start_offset;
    auto *path = reinterpret_cast<const char *>(control.buffer.addr) + control.start_offset;
    auto *dst = reinterpret_cast<int32_t *>(output.buffer.addr) + output.start_offset;
    const std::string directory(path);
    int events = open((directory + "/events").c_str(), O_WRONLY | O_NONBLOCK);
    if (events < 0) return;
    const int32_t step = src[0];
    if (write(events, step == 16 ? "A" : "B", 1) == 1 && wait_for_release(directory, step)) {
        for (uint32_t i = 0; i < input.shapes[0]; ++i) {
            dst[i] = src[i] + 1;
        }
        if (write(events, step == 16 ? "a" : "b", 1) != 1) dst[0] = -1;
    }
    close(events);
}
