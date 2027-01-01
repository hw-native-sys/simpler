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

/**
 * ACL / RT Error-Code Names and Triage Hints (host)
 *
 * Names the CANN return codes this project actually hits, so a host failure line carries
 * more than a bare integer. Only the codes we have seen and can say something useful about
 * are listed; anything else is reported as unknown rather than guessed at.
 *
 * Values mirror CANN's acl/error_codes/rt_error_codes.h. They are spelled as literals here
 * so this header stays free of any CANN include and can be unit-tested on a host without a
 * toolkit installed.
 *
 * Full triage steps: docs/troubleshooting/device-error-codes.md
 */

#pragma once

#include <cstdint>

#include "utils/device_reset_error.h"

// a5 DeviceRunner fail-fast sentinel: the device was marked unusable and the runner refused
// to run. Not a CANN code -- it never leaves this project.
#define SIMPLER_DEVICE_UNUSABLE (-1)

// Symbolic name of a CANN return code, or nullptr when the code is not one we have
// characterised. Callers use nullptr to suppress the annotation instead of guessing.
static inline const char *acl_error_name(int32_t rc) {
    switch (rc) {
    case SIMPLER_DEVICE_UNUSABLE:
        return "SIMPLER_DEVICE_UNUSABLE";
    case 107022:
        return "ACL_ERROR_RT_DEVICE_TASK_ABORT";
    case 207001:
        return "ACL_ERROR_RT_MEMORY_ALLOCATION";
    case 507000:
        return "ACL_ERROR_RT_INTERNAL_ERROR";
    case 507014:
        return "ACL_ERROR_RT_AICORE_TIMEOUT";
    case 507015:
        return "ACL_ERROR_RT_AICORE_EXCEPTION";
    case 507017:
        return "ACL_ERROR_RT_AICPU_TIMEOUT";
    case 507018:
        return "ACL_ERROR_RT_AICPU_EXCEPTION";
    case 507046:
        return "ACL_ERROR_RT_STREAM_SYNC_TIMEOUT";
    case 507899:
        return "ACL_ERROR_RT_DRV_INTERNAL_ERROR";
    default:
        return nullptr;
    }
}

// One-sentence meaning of a CANN return code, in terms of what it means *for this project*.
static inline const char *acl_error_desc(int32_t rc) {
    switch (rc) {
    case SIMPLER_DEVICE_UNUSABLE:
        return "the DeviceRunner had already marked this device unusable and refused to run";
    case 107022:
        return "the device task was aborted, usually as collateral damage after another task on the "
               "same device faulted";
    case 207001:
        return "device memory allocation failed (out of memory)";
    case 507000:
        return "runtime internal error -- on a5 this is what an AICPU op timeout surfaces as at "
               "stream sync";
    case 507014:
        return "an AICore task exceeded its execution timeout";
    case 507015:
        return "an AICore task raised an exception";
    case 507017:
        return "an AICPU task exceeded its execution timeout";
    case 507018:
        return "an AICPU task raised an exception; several distinct on-device mechanisms all surface "
               "as this one generic code";
    case 507046:
        return "the host timed out waiting on a stream sync; the device never reported completion";
    case 507899:
        return "driver internal error -- typically a sticky error returned by every later call on an "
               "already-poisoned context, so it is a symptom of an earlier failure, not the cause";
    default:
        return nullptr;
    }
}

// What to do next about a CANN return code. nullptr when we have nothing specific to say.
static inline const char *acl_error_hint(int32_t rc) {
    switch (rc) {
    case SIMPLER_DEVICE_UNUSABLE:
        return "look for the earlier failure that marked the device unusable; this line is a "
               "consequence of it";
    case 107022:
    case 507899:
        return "look further up the log for the first failure on this device -- this code is fallout, "
               "not the root cause";
    case 207001:
        return "reduce the workload's device memory footprint, or check whether another process is "
               "holding memory on this device";
    case 507000:
    case 507014:
    case 507017:
    case 507018:
    case 507046:
        return "do NOT read this as 'deadlock' or 'OOM' on its own -- it is a generic host-side code. "
               "Grep the host log for 'orch_error_code=' / 'sched_error_code=' / 'sub_class=' to get "
               "the device-classified reason, and read the device log for the detector that fired";
    case 507015:
        return "find the faulting AICore kernel in the device log; this is a kernel-side fault, not a "
               "capacity or scheduling problem";
    default:
        return nullptr;
    }
}

// Explicit CANN device-memory exhaustion code (ACL_ERROR_RT_MEMORY_ALLOCATION).
static inline bool acl_error_is_oom(int32_t rc) { return rc == 207001; }

// CANN return codes that indicate a device or driver fault requiring a reset
// rather than a transient capacity refusal.
static inline bool acl_error_requires_device_reset(int32_t rc) noexcept {
    return simpler_error_requires_device_reset(rc);
}

// Whether a platform allocation failure status represents a retryable capacity
// refusal (explicit OOM 207001, unspecified 0 status, or legacy negative
// test-stub codes) rather than a permanent parameter/driver/reset fault.
static inline bool acl_error_is_retryable_capacity_failure(int32_t rc) noexcept {
    if (acl_error_requires_device_reset(rc)) return false;
    if (acl_error_is_oom(rc)) return true;
    return rc <= 0;
}

namespace simpler {

// Allocation-free cleanup outcome shared across multi-resource release paths.
// Preserves the first ordinary error while separately latching any reset fault
// so callers stop issuing further device operations immediately.
struct DeviceReleaseOutcome {
    int first_error{0};
    int reset_error{0};

    // Records one release return code. Returns true if further release calls
    // may continue, or false once a reset-requiring fault is latched.
    bool record(int rc) noexcept {
        if (rc != 0 && first_error == 0) first_error = rc;
        if (reset_error == 0 && acl_error_requires_device_reset(rc)) reset_error = rc;
        return reset_error == 0;
    }

    bool merge(const DeviceReleaseOutcome &other) noexcept {
        if (other.first_error != 0 && first_error == 0) first_error = other.first_error;
        if (reset_error == 0 && other.reset_error != 0) reset_error = other.reset_error;
        return reset_error == 0;
    }

    bool has_reset() const noexcept { return reset_error != 0; }
    int error_or_reset() const noexcept { return reset_error != 0 ? reset_error : first_error; }
    int first_or_reset() const noexcept { return first_error != 0 ? first_error : reset_error; }
};

}  // namespace simpler
