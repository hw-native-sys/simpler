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

#include <cstdint>
#include <filesystem>
#include <string>

namespace simpler::dfx {

// Identifies the Program chip.run span in Host STRACE. Kernel replay has
// no corresponding Host call, so it leaves this annotation empty.
struct HostInvocation {
    uint64_t pid{};
    uint64_t inv{};
};

// A pending END can precede the last buffer on a separate ready queue.
// Both terminal results consume the END exactly once.
enum class PublishResult { Pending, Published, Failed };

// Reserve on the first actual execution. Concurrent recordings may use
// the same output prefix, including recordings in different processes.
inline std::filesystem::path reserve_recording_directory(const std::filesystem::path &root) {
    std::error_code ec;
    std::filesystem::create_directories(root, ec);
    if (ec) return {};
    for (uint64_t index = 0;; ++index) {
        auto path = root / ("recording_" + std::to_string(index));
        if (std::filesystem::create_directory(path, ec)) return path;
        if (ec || index == UINT64_MAX) return {};
    }
}

}  // namespace simpler::dfx
