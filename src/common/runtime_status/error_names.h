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

// Host diagnostics use the selected catalogue. Only legacy reports with a
// unique interpretation have a short-code alias. Short 104 has its own entry.
#ifndef SRC_COMMON_RUNTIME_STATUS_ERROR_NAMES_H_
#define SRC_COMMON_RUNTIME_STATUS_ERROR_NAMES_H_

#include <stddef.h>
#include <stdint.h>
#include "short_error_values.h"

#ifndef SIMPLER_ERROR_SCOPE_DEADLOCK
#error "include the runtime's runtime_status.h before error_names.h"
#endif

typedef struct {
    int32_t code;
    int32_t alias;
    const char *name;
    const char *description;
    const char *hint;
} RuntimeErrorInfo;

static const RuntimeErrorInfo kRuntimeErrors[] = {
#include "error_entries.inc"
};

static inline const RuntimeErrorInfo *runtime_error_info(int32_t code) {
    if (code > 0) {
        for (size_t i = 0; i < sizeof(kRuntimeErrors) / sizeof(kRuntimeErrors[0]); ++i) {
            const RuntimeErrorInfo *entry = &kRuntimeErrors[i];
            if (entry->code == code || entry->alias == code) return entry;
        }
    }
    return NULL;
}

// This lookup affects diagnostics only. The caller retains its original signed status.
static inline int32_t error_lookup_code(int32_t code) {
    const RuntimeErrorInfo *entry = runtime_error_info(code);
    return entry ? entry->code : code;
}

static inline const char *error_name(int32_t code) {
    if (code == SIMPLER_ERROR_NONE) return "none";
    const RuntimeErrorInfo *entry = runtime_error_info(code);
    return entry ? entry->name : "unknown";
}

static inline const char *error_desc(int32_t code) {
    if (code == SIMPLER_ERROR_NONE) return "no error";
    const RuntimeErrorInfo *entry = runtime_error_info(code);
    return entry ? entry->description : "";
}

static inline const char *error_hint(int32_t code) {
    const RuntimeErrorInfo *entry = runtime_error_info(code);
    return entry ? entry->hint : "";
}

// Report the field selected by latched_error_code(), including when both carry a failure.
static inline const char *latched_error_field(int32_t orch_error_code, int32_t sched_error_code) {
    (void)sched_error_code;
    return orch_error_code != SIMPLER_ERROR_NONE ? "orch_error_code" : "sched_error_code";
}

#endif  // SRC_COMMON_RUNTIME_STATUS_ERROR_NAMES_H_
