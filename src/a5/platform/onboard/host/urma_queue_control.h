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

#include <optional>
#include "acl/acl.h"
#include "platform_comm/urma_run_lease.h"
#include "common/unified_log.h"
#include "../urma_queue_command.h"
#include "aiv_control_binary.h"

namespace simpler::urma {

// A stopped Run owns this domain until the AIV has stopped and both queue tails have been published.
class UrmaQueueControl {
public:
    enum class PendingCause { None, BudgetExhausted, ControlInFlight, QueuePending };

    bool has_command() const { return active_.has_value(); }
    int last_error() const { return last_error_; }
    PendingCause last_pending_cause() const { return last_pending_cause_; }

    UrmaScanState run(QueueCommand command, UrmaWait mode, const UrmaLaunchPermission &permission) {
        last_pending_cause_ = PendingCause::None;
        last_error_ = 0;
        if (mode.blocking() && mode.remaining_ms() == 0) {
            last_pending_cause_ = active_ ? PendingCause::ControlInFlight : PendingCause::BudgetExhausted;
            return UrmaScanState::PENDING;
        }
        if (!active_) {
            const auto gate = permission.lock();
            if (!gate || !gate->open()) return UrmaScanState::LAUNCH_BLOCKED;
            if (!open()) return UrmaScanState::FAILED;
            // An errored kernel can leave a stream idle without writing its result.
            const uint32_t unwritten = UINT32_MAX;
            if (!ok(aclrtMemcpy(result_, sizeof(unwritten), &unwritten, sizeof(unwritten), ACL_MEMCPY_HOST_TO_DEVICE),
                    "initialize result"))
                return UrmaScanState::FAILED;
            command.result_address = reinterpret_cast<uint64_t>(result_);
            aclrtLaunchKernelAttr engine{};
            engine.id = ACL_RT_LAUNCH_KERNEL_ATTR_ENGINE_TYPE;
            engine.value.engineType = ACL_RT_ENGINE_TYPE_AIV;
            aclrtLaunchKernelCfg config{&engine, 1};
            if (!gate->submit([&] {
                    if (ok(aclrtLaunchKernelWithHostArgs(
                               function_, 1, stream_, &config, &command, sizeof(command), nullptr, 0
                           ),
                           "launch")) {
                        active_ = command;
                        stopped_ = false;
                    }
                }))
                return UrmaScanState::LAUNCH_BLOCKED;
            if (!active_) return UrmaScanState::FAILED;
        }
        if (command.action != active_->action || command.address != active_->address ||
            command.depth != active_->depth || command.completed != active_->completed ||
            command.target != active_->target || command.sq_depth != active_->sq_depth ||
            command.completed_bb != active_->completed_bb || command.target_bb != active_->target_bb) {
            LOG_ERROR("URMA queue control: command mismatch with active control operation");
            return UrmaScanState::FAILED;
        }

        if (!stopped_) {
            if (!mode.blocking()) {
                aclrtStreamStatus status{};
                if (!ok(aclrtStreamQuery(stream_, &status), "query")) return UrmaScanState::FAILED;
                if (status == ACL_STREAM_STATUS_NOT_READY) {
                    last_pending_cause_ = PendingCause::ControlInFlight;
                    return UrmaScanState::PENDING;
                }
                if (status != ACL_STREAM_STATUS_COMPLETE) {
                    LOG_ERROR("URMA queue control: unexpected stream query status %d", static_cast<int>(status));
                    return UrmaScanState::FAILED;
                }
            } else {
                const int remaining = mode.remaining_ms();
                if (remaining == 0) {
                    last_pending_cause_ = PendingCause::ControlInFlight;
                    return UrmaScanState::PENDING;
                }
                const auto rc = aclrtSynchronizeStreamWithTimeout(stream_, remaining);
                if (rc == ACL_ERROR_RT_STREAM_SYNC_TIMEOUT) {
                    last_pending_cause_ = PendingCause::ControlInFlight;
                    return UrmaScanState::PENDING;
                }
                if (!ok(rc, "wait")) return UrmaScanState::FAILED;
            }
            stopped_ = true;
        }
        uint32_t result = UINT32_MAX;
        if (!ok(aclrtMemcpy(&result, sizeof(result), result_, sizeof(result), ACL_MEMCPY_DEVICE_TO_HOST), "result"))
            return UrmaScanState::FAILED;
        active_.reset();
        if (result == static_cast<uint32_t>(UrmaQueueState::PENDING)) {
            last_pending_cause_ = PendingCause::QueuePending;
            return UrmaScanState::PENDING;
        }
        if (result == static_cast<uint32_t>(UrmaQueueState::READY)) return UrmaScanState::READY;
        if ((result & 0xffffu) == static_cast<uint32_t>(UrmaQueueState::FAILED)) {
            last_error_ = static_cast<int>(result >> 16);
            LOG_ERROR("URMA queue control: AIV reported queue failure (cqe_error=%d)", last_error_);
        } else {
            LOG_ERROR("URMA queue control: AIV returned unexpected result 0x%x", result);
        }
        return UrmaScanState::FAILED;
    }

    bool close() {
        if (has_command()) return false;
        last_pending_cause_ = PendingCause::None;
        if (stream_ && !ok(aclrtDestroyStream(stream_), "destroy stream")) return false;
        stream_ = nullptr;
        if (result_ && !ok(aclrtFree(result_), "free result")) return false;
        result_ = nullptr;
        if (binary_ && !ok(aclrtBinaryUnLoad(binary_), "unload binary")) return false;
        binary_ = nullptr;
        function_ = nullptr;
        return true;
    }

private:
    bool ok(aclError rc, const char *operation) {
        if (rc == ACL_SUCCESS) return true;
        last_error_ = static_cast<int>(rc);
        LOG_ERROR("URMA queue control: %s failed: %d", operation, static_cast<int>(rc));
        return false;
    }

    bool open() {
        if (!binary_) {
            const auto path = a5::aiv_control_binary(reinterpret_cast<const void *>(&control_library_anchor));
            if (path.empty()) {
                LOG_ERROR("URMA queue control: control binary path is empty");
                return false;
            }
            if (!ok(aclrtBinaryLoadFromFile(path.c_str(), nullptr, &binary_), "load binary")) return false;
        }
        if (!function_ &&
            !ok(aclrtBinaryGetFunction(binary_, "simpler_urma_queue_control", &function_), "get function"))
            return false;
        if (!stream_ && !ok(aclrtCreateStream(&stream_), "create stream")) return false;
        return result_ || ok(aclrtMalloc(&result_, sizeof(uint32_t), ACL_MEM_MALLOC_HUGE_FIRST), "allocate result");
    }

    static void control_library_anchor() {}

    int last_error_ = 0;
    aclrtBinHandle binary_ = nullptr;
    aclrtFuncHandle function_ = nullptr;
    aclrtStream stream_ = nullptr;
    void *result_ = nullptr;
    std::optional<QueueCommand> active_;
    bool stopped_ = false;
    PendingCause last_pending_cause_ = PendingCause::None;
};

}  // namespace simpler::urma
