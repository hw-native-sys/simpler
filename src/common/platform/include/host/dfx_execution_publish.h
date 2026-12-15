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
#include <memory>
#include <mutex>
#include <string>

#include "common/dfx_execution.h"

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

// mkdir arbitrates between independent workers and processes sharing a prefix.
inline std::filesystem::path reserve_recording_directory(const std::filesystem::path &root) {
    if (root.empty()) return {};
    std::error_code ec;
    std::filesystem::create_directories(root, ec);
    if (ec) return {};
    for (uint64_t index = 0;; ++index) {
        auto path = root / ("recording_" + std::to_string(index));
        if (std::filesystem::create_directory(path, ec)) return path;
        if ((ec && ec != std::errc::file_exists) || index == UINT64_MAX) return {};
    }
}

// Collectors can finish in any order. Only the recording owner is exclusive.
inline std::filesystem::path execution_directory(const std::filesystem::path &recording, uint64_t sequence) {
    if (recording.empty() || sequence == 0) return {};
    auto path = recording / ("execution_" + std::to_string(sequence));
    std::error_code ec;
    if (std::filesystem::create_directories(path, ec) ||
        (!ec && std::filesystem::is_directory(std::filesystem::symlink_status(path, ec)))) {
        return path;
    }
    return {};
}

// A tagged recording always needs its device END. Direct collectors
// without the execution protocol already received their final directory.
inline std::filesystem::path
publication_directory(const std::filesystem::path &recording, uint64_t key, uint64_t sequence) {
    if (sequence == 0 && (key & DFX_RECORDING_KEY_TAG) == 0) return recording;
    return execution_directory(recording, sequence);
}

// One handle per Program submission or Kernel recording. Copies held by
// independent writers share the reservation, even after the submitter exits.
class RecordingOutput {
public:
    RecordingOutput() = default;
    explicit RecordingOutput(const std::filesystem::path &prefix) :
        state_(std::make_shared<State>()) {
        std::error_code ec;
        if (prefix.empty()) return;
        const auto absolute = std::filesystem::absolute(prefix, ec);
        if (!ec) state_->root = std::filesystem::weakly_canonical(absolute, ec);
        if (ec) state_->root.clear();
    }

    explicit operator bool() const { return state_ != nullptr; }

    std::filesystem::path directory() const {
        if (!state_) return {};
        std::scoped_lock<std::mutex> lock(state_->mutex);
        if (state_->path.empty()) state_->path = reserve_recording_directory(state_->root);
        return state_->path;
    }

    std::filesystem::path execution(uint64_t sequence) const {
        if (sequence == 0) return {};
        return execution_directory(directory(), sequence);
    }

private:
    struct State {
        std::filesystem::path root;
        std::mutex mutex;
        std::filesystem::path path;
    };
    std::shared_ptr<State> state_;
};

}  // namespace simpler::dfx
