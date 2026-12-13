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

#include <atomic>
#include <cstdint>

enum class RunProgressState : uint8_t {
    Idle,
    Enqueuing,
    Submitted,
    DeviceComplete,
    Drained,
};

/**
 * One execution owner publishes progress to observers. A move transfers
 * ownership before publication to a new observer. Drained publishes the
 * outcome of cleanup, including the separate physical completion proof.
 */
class RunProgress {
public:
    RunProgress() = default;
    RunProgress(const RunProgress &) = delete;
    RunProgress &operator=(const RunProgress &) = delete;
    RunProgress(RunProgress &&other) noexcept :
        state_(other.state_.exchange(RunProgressState::Idle, std::memory_order_acq_rel)) {}
    RunProgress &operator=(RunProgress &&) = delete;

    void publish(RunProgressState state) noexcept { state_.store(state, std::memory_order_release); }
    RunProgressState state() const noexcept { return state_.load(std::memory_order_acquire); }

private:
    std::atomic<RunProgressState> state_{RunProgressState::Idle};
};
