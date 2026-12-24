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

#include <stdint.h>
#include "short_error_values.h"

// The same platform include tree selects both kernel and runtime numbers.
#if __has_include(<common/platform_config.h>)
#include <common/simpler_runtime_error_codes.h>
#else
// A platform-neutral caller uses the original short-code contract.
#include "short/runtime_error_codes.h"
#endif

// A positive orchestration or scheduler code reaches the caller as its negative.

#define SIMPLER_ERROR_NONE 0

enum {
    /* Ceiling of the short-code contract used by other platforms. A2/A3
       classified codes are six digits and do not use this range test. */
    PTO_RUNTIME_LATCHED_CODE_MAX = 999,
    /* Fixed public Host ABI, independent of the device code catalogue. */
    PTO_RUNTIME_ERR_BASE = -1000,
    /* A host-side failure whose diagnosis is the log line that preceded it. */
    PTO_RUNTIME_ERR_INTERNAL = PTO_RUNTIME_ERR_BASE,
    /* The request names a capability this platform/runtime does not implement. */
    PTO_RUNTIME_ERR_UNSUPPORTED = PTO_RUNTIME_ERR_BASE - 1,
    PTO_RUNTIME_ERR_PREPARED_INCOMPATIBLE = PTO_RUNTIME_ERR_BASE - 2,
    /* The call is structurally valid but conflicts with the context's
       execution mode or lifecycle (e.g. launch before kernel initialization). */
    PTO_RUNTIME_ERR_INVALID_STATE = PTO_RUNTIME_ERR_BASE - 3,
    /* A caller supplied an invalid pointer, id, size, or other argument. */
    PTO_RUNTIME_ERR_INVALID_ARGUMENT = PTO_RUNTIME_ERR_BASE - 4,
    /* BASE - 5 is reserved for diagnostic collector capacity refusal. */
    /* A prepare could not take the device resources it needs now, and a
       consumer that still holds some of them has a retirement this context will
       reach. The plan is kept and retried once that consumer finishes, so this
       is a wait rather than a failure and the caller must not discard the run. */
    SIMPLER_RUNTIME_ERR_RESOURCE_WAIT = PTO_RUNTIME_ERR_BASE - 6,
    /* A prepare could not take the device resources it needs and no consumer
       remains whose retirement could supply them: either none ever held any, or
       this plan has already waited for every one that did. Terminal. */
    SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE = PTO_RUNTIME_ERR_BASE - 7,
    /* Reserved for simpler_wait_run: this wait did not observe the result.
       The run remains live and may be waited/finalized again. Never store this
       operation result as the execution's terminal error. */
    SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE = PTO_RUNTIME_ERR_BASE - 8,
    /* Host register/unregister succeeded, but restoring the caller context failed. */
    SIMPLER_HOST_DDR_CONTEXT_RESTORE_FAILED = PTO_RUNTIME_ERR_BASE - 9,
    /* A requested Core Swimlane capture could not be published after device retirement. */
    SIMPLER_RUNTIME_ERR_CORE_SWIMLANE_PUBLICATION = PTO_RUNTIME_ERR_BASE - 10,
    /* Ordinary execution continued after a recoverable Core Swimlane setup failure. */
    SIMPLER_RUNTIME_ERR_CORE_SWIMLANE_INITIALIZATION = PTO_RUNTIME_ERR_BASE - 11,
    /* The Run has no valid URMA retirement proof. Queue and operand ownership stays unresolved. */
    SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED = PTO_RUNTIME_ERR_BASE - 12,
    /* A cancelled gate drained without entering user execution. */
    SIMPLER_NATIVE_RUN_CANCELLED = PTO_RUNTIME_ERR_BASE - 13,
};

/**
 * A launch result that is not a failure of the run.
 *
 * Every diagnostic output slot or terminal bank some enabled owner needs is
 * still held by a run ahead. Nothing was submitted and nothing was admitted:
 * the run keeps its prepared state and may be launched again, unchanged, once
 * `simpler_diagnostic_credit_generation_ctx` advances. A caller that treats it
 * as a failure turns a run that is merely waiting into one that is lost.
 *
 * It sits in its own enum because the Host band's other members are
 * externally-contracted legacy names this one does not join.
 */
enum {
    SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL = PTO_RUNTIME_ERR_BASE - 5,
};

// Device failures may have the same signed value as a Host control code.
// Only an identified completion event can authorize replacing a wait error.
typedef struct SimplerFinalizeResult {
    int code;
    int device_failure;
    int replace_wait_error;
} SimplerFinalizeResult;

static inline int is_core_swimlane_capture_error(int rc) {
    return rc == SIMPLER_RUNTIME_ERR_CORE_SWIMLANE_INITIALIZATION ||
           rc == SIMPLER_RUNTIME_ERR_CORE_SWIMLANE_PUBLICATION;
}

/** Return values from simpler_poll_run(). */
enum {
    SIMPLER_NATIVE_RUN_POLL_ERROR = PTO_RUNTIME_ERR_INTERNAL,
    SIMPLER_NATIVE_RUN_POLL_NOT_READY = 0,
    SIMPLER_NATIVE_RUN_POLL_COMPLETE = 1,
};

// Only the two public orchestration errors (including their legacy values)
// carry catalogue semantics when passed through rt_report_fatal.
static inline int is_application_fatal_code(int32_t code) {
    return code != SIMPLER_ERROR_NONE && code != SIMPLER_ERROR_EXPLICIT_ORCH_FATAL &&
           code != SIMPLER_SHORT_EXPLICIT_ORCH_FATAL && code != SIMPLER_ERROR_INVALID_ARGS &&
           code != SIMPLER_SHORT_INVALID_ARGS;
}

// Both records are retained. The orchestration code has priority for the caller.
static inline int32_t latched_error_code(int32_t orch_error_code, int32_t sched_error_code) {
    return orch_error_code != SIMPLER_ERROR_NONE ? orch_error_code : sched_error_code;
}

static inline int32_t runtime_status_from_error_code(int32_t code) { return code > 0 ? -code : code; }

static inline int32_t runtime_status_from_error_codes(int32_t orch_error_code, int32_t sched_error_code) {
    return runtime_status_from_error_code(latched_error_code(orch_error_code, sched_error_code));
}
