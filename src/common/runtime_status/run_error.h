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
#include <initializer_list>

#include "common/device_run_result.h"
#include "common/unified_log.h"
#include "error_codes.h"
#include "utils/device_reset_error.h"

namespace simpler::runtime_status {

// A rollback failure invalidates a control response that would let the caller retry.
inline int select_prepare_error(
    bool local_program, int prepare_rc, int unbind_rc, int release_rc = 0, int reclaim_rc = 0,
    const char *trace_attrs = ""
) {
    const int rollback_rc = unbind_rc != 0 ? unbind_rc : release_rc;
    const bool preserve = local_program && prepare_rc != 0 && prepare_rc != PTO_RUNTIME_ERR_PREPARED_INCOMPATIBLE &&
                          prepare_rc != SIMPLER_RUNTIME_ERR_RESOURCE_WAIT &&
                          prepare_rc != SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL;
    if (!preserve && simpler_error_requires_device_reset(rollback_rc)) return rollback_rc;
    if (!preserve && simpler_error_requires_device_reset(reclaim_rc) &&
        !simpler_error_requires_device_reset(prepare_rc)) {
        return reclaim_rc;
    }
    if (!preserve && rollback_rc != 0) return rollback_rc;
    if (preserve && (rollback_rc != 0 || reclaim_rc != 0)) {
        LOG_ERROR(
            "prepare failed: rc=%d unbind=%d release=%d reclaim=%d (%s)", prepare_rc, unbind_rc, release_rc, reclaim_rc,
            trace_attrs
        );
    }
    // Obsolete workspace reclamation runs only after rollback has succeeded.
    return prepare_rc != 0 ? prepare_rc : reclaim_rc;
}

// Only a drain failure can be refined by the device terminal. A launch
// failure still outranks cleanup, even when a later drain reports an error.
enum class ExecutionFailure : uint8_t { None, Launch, DeviceDrain };

// Lives on the finalizer's stack, including after the native context is gone.
// The platform can return early with a retained carrier without losing the verdict.
struct ProgramError {
    ProgramError() = default;
    ProgramError(int rc, ExecutionFailure source) :
        execution_rc(source == ExecutionFailure::None ? 0 : rc),
        from_device_drain(source == ExecutionFailure::DeviceDrain) {}

    int execution_rc{0};
    bool from_device_drain{false};
    SimplerFinalizeResult device{};

    void select_device_failure(const DeviceRunTerminal &terminal, const char *trace_attrs, int event_rc = 0) {
        if (!from_device_drain || execution_rc == 0 || terminal.state != DeviceRunTerminalState::Failed) return;
        if (execution_rc != terminal.code)
            LOG_ERROR("Program device failure %d, execution status %d (%s)", terminal.code, execution_rc, trace_attrs);
        device = {terminal.code, 1, event_rc == 507018};
    }

    void note_cleanup(std::initializer_list<int> errors) const {
        if (execution_rc == 0) return;
        for (int rc : errors)
            if (rc != 0)
                LOG_ERROR(
                    "Program failure %d, cleanup failed: %d", device.device_failure ? device.code : execution_rc, rc
                );
    }

    SimplerFinalizeResult report(int platform_rc) const {
        if (execution_rc == 0) return {platform_rc, 0, 0};
        if (platform_rc != execution_rc) note_cleanup({platform_rc});
        if (device.device_failure) return device;
        return {execution_rc, 0, 0};
    }
};

// The blocking C API reserves these values for retrying prepare or an
// incomplete wait. The structured finalize result retains the device code.
inline int blocking_run_status(const SimplerFinalizeResult &result, int run_rc) {
    if (result.device_failure &&
        (result.code == SIMPLER_RUNTIME_ERR_RESOURCE_WAIT || result.code == SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE)) {
        LOG_ERROR(
            "simpler_run: device failure %d conflicts with a retry status, returning %d", result.code,
            PTO_RUNTIME_ERR_INTERNAL
        );
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    return result.code != 0 ? result.code : run_rc;
}

}  // namespace simpler::runtime_status
