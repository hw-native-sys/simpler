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
 * Error-code name tables: every code an operator can see must translate to text.
 *
 * The e2e coverage in tests/st/runtime_fatal_codes only reaches the codes a workload can
 * actually provoke. Codes 10, 11 and 103 are argued unreachable there and so have no ST --
 * but an unreachable code is exactly the one that shows up as a bare number on the day it
 * finally fires. These tests hold the tables complete regardless of reachability.
 */

#include <gtest/gtest.h>

#include <cstring>

#include "runtime_status.h"

#include "runtime_status/error_names.h"

#include "host/acl_error_names.h"

namespace {

bool is_blank(const char *s) { return s == nullptr || s[0] == '\0'; }

#if SIMPLER_ERROR_READY_QUEUE_BUDGET != SIMPLER_ERROR_READY_QUEUE_OVERFLOW
TEST(RuntimeErrorNames, ShortReportsKeepTheirStatusAndUseTheClassifiedDiagnosis) {
    constexpr int32_t classified[] = {
        0, 100401, 100502, 100102, 100601, 100801, 0, 100301, 100901, 101001, 100402, 100702, 100202,
    };
    constexpr int32_t scheduler[] = {200201, 200501, 200502, 200503, 104, 200301, 200302, 200303, 400101};
    for (int32_t code = 1; code <= 12; ++code) {
        if (classified[code] == 0) continue;
        EXPECT_EQ(error_lookup_code(code), classified[code]);
        EXPECT_EQ(runtime_status_from_error_code(code), -code);
    }
    for (int32_t code = 100; code <= 108; ++code) {
        EXPECT_EQ(error_lookup_code(code), scheduler[code - 100]);
        EXPECT_EQ(runtime_status_from_error_code(code), -code);
    }
}
#endif

TEST(RuntimeErrorNames, EveryCodeHasNameDescAndHint) {
    for (const auto &entry : kRuntimeErrors) {
        const auto code = entry.code;
        EXPECT_STREQ(error_name(code), entry.name);
        EXPECT_STREQ(error_desc(code), entry.description);
        EXPECT_STREQ(error_hint(code), entry.hint);
        EXPECT_STRNE(error_name(code), "unknown") << "code " << code << " is missing from the name table";
        EXPECT_FALSE(is_blank(error_desc(code))) << "code " << code << " has no description";
        EXPECT_FALSE(is_blank(error_hint(code))) << "code " << code << " has no triage hint";
    }
}

TEST(RuntimeErrorNames, ActiveCodesHaveDistinctNames) {
    for (const auto &left : kRuntimeErrors) {
        for (const auto &right : kRuntimeErrors) {
            if (left.code == right.code) continue;
            // The old combined 104 and classified enqueue failure have the same name.
            if (left.code == 104 || right.code == 104) continue;
            EXPECT_STRNE(left.name, right.name);
        }
    }
}

// These public macros are used in preprocessor expressions by existing callers.
#if SIMPLER_ERROR_READY_QUEUE_OVERFLOW != SIMPLER_SHORT_READY_QUEUE_OVERFLOW
#if SIMPLER_ERROR_READY_QUEUE_OVERFLOW != 200101 || SIMPLER_ERROR_READY_QUEUE_BUDGET != 100201 || \
    SIMPLER_ERROR_EXPLICIT_ORCH_FATAL != 101001 || SIMPLER_ERROR_KERNEL_INDEX_OUT_OF_RANGE != 200302
#error "A2/A3 runtime error constants must expand to their classified numbers"
#endif
#else
#if SIMPLER_ERROR_READY_QUEUE_OVERFLOW != 104 || SIMPLER_ERROR_READY_QUEUE_BUDGET != 104 || \
    SIMPLER_ERROR_EXPLICIT_ORCH_FATAL != 9 || SIMPLER_ERROR_KERNEL_INDEX_OUT_OF_RANGE != 106
#error "short-code runtime error constants must retain their numbers"
#endif
#endif

TEST(RuntimeErrorNames, LookupUsesThePlatformsContract) {
    EXPECT_STREQ(error_name(105), "KERNEL_INVALID_OUTPUT");
    EXPECT_STREQ(error_name(106), "KERNEL_INDEX_OUT_OF_RANGE");
    EXPECT_STREQ(error_name(107), "KERNEL_NON_FINITE_VALUE");
    if (std::strcmp(SIMPLER_PLATFORM_NAME, "a5sim") == 0) {
        EXPECT_STREQ(error_name(300204), "unknown");
        EXPECT_STREQ(error_name(300205), "unknown");
        EXPECT_STREQ(error_name(200302), "unknown");
        EXPECT_TRUE(is_blank(error_desc(200302)));
        EXPECT_TRUE(is_blank(error_hint(200302)));
        EXPECT_STREQ(error_name(100201), "unknown");
        EXPECT_STREQ(error_name(9), "EXPLICIT_ORCH_FATAL");
        return;
    }
    EXPECT_STREQ(error_name(300204), "TMR_INSTANCE_CREATE_FAILED");
    EXPECT_STREQ(error_name(300205), "TMR_INSTANCE_RESET_FAILED");
    EXPECT_STREQ(error_name(104), "READY_QUEUE_OVERFLOW");
    EXPECT_STREQ(error_name(101001), "EXPLICIT_ORCH_FATAL");
    EXPECT_STREQ(error_name(200302), "KERNEL_INDEX_OUT_OF_RANGE");
    EXPECT_STREQ(error_name(100201), "READY_QUEUE_BUDGET");
    EXPECT_STRNE(error_desc(104), error_desc(200101));
    EXPECT_STREQ(error_name(200101), "READY_QUEUE_OVERFLOW");
    EXPECT_STREQ(error_name(207001), "unknown");  // ACL, not Simpler.
}

TEST(RuntimeErrorNames, ExistingSelectionAndHostControlStatuses) {
    EXPECT_EQ(
        runtime_status_from_error_codes(SIMPLER_ERROR_FLOW_CONTROL_DEADLOCK, SIMPLER_ERROR_SCHEDULER_TIMEOUT),
        -SIMPLER_ERROR_FLOW_CONTROL_DEADLOCK
    );
    EXPECT_EQ(runtime_status_from_error_code(-200201), -200201);
    EXPECT_EQ(SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL, -1005);
    EXPECT_EQ(SIMPLER_RUNTIME_ERR_RESOURCE_WAIT, -1006);
    EXPECT_EQ(SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE, -1008);
    EXPECT_EQ(SIMPLER_NATIVE_RUN_CANCELLED, -1013);
    EXPECT_EQ(SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE, -1007);
}

TEST(RuntimeErrorNames, NoErrorIsNotAnError) {
    EXPECT_STREQ(error_name(SIMPLER_ERROR_NONE), "none");
    EXPECT_TRUE(is_blank(error_hint(SIMPLER_ERROR_NONE)));
}

// An unrecognised code must be reported as such. Annotating it with a neighbouring code's
// text would be worse than printing the bare number.
TEST(RuntimeErrorNames, UnknownCodeFallsBack) {
    for (int32_t code : {6, 42, 99, 9999, -1}) {
        EXPECT_STREQ(error_name(code), "unknown") << "code " << code;
        EXPECT_TRUE(is_blank(error_desc(code))) << "code " << code;
        EXPECT_TRUE(is_blank(error_hint(code))) << "code " << code;
    }
}

// The status and its log annotation must select the same field, even when both are set.
TEST(RuntimeErrorNames, LatchedCodePicksTheNonZeroField) {
    EXPECT_EQ(latched_error_code(SIMPLER_ERROR_SCOPE_DEADLOCK, SIMPLER_ERROR_NONE), SIMPLER_ERROR_SCOPE_DEADLOCK);
    EXPECT_STREQ(latched_error_field(SIMPLER_ERROR_SCOPE_DEADLOCK, SIMPLER_ERROR_NONE), "orch_error_code");

    EXPECT_EQ(latched_error_code(SIMPLER_ERROR_NONE, SIMPLER_ERROR_SCHEDULER_TIMEOUT), SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_STREQ(latched_error_field(SIMPLER_ERROR_NONE, SIMPLER_ERROR_SCHEDULER_TIMEOUT), "sched_error_code");

    EXPECT_EQ(latched_error_code(SIMPLER_ERROR_NONE, SIMPLER_ERROR_NONE), SIMPLER_ERROR_NONE);
}

TEST(RuntimeErrorNames, StatusAndLogAgreeWhenBothFieldsAreSet) {
    EXPECT_EQ(
        latched_error_code(SIMPLER_ERROR_INVALID_ARGS, SIMPLER_ERROR_SCHEDULER_TIMEOUT), SIMPLER_ERROR_INVALID_ARGS
    );
    EXPECT_STREQ(latched_error_field(SIMPLER_ERROR_INVALID_ARGS, SIMPLER_ERROR_SCHEDULER_TIMEOUT), "orch_error_code");
    EXPECT_EQ(
        runtime_status_from_error_codes(SIMPLER_ERROR_INVALID_ARGS, SIMPLER_ERROR_SCHEDULER_TIMEOUT),
        -SIMPLER_ERROR_INVALID_ARGS
    );
    EXPECT_EQ(
        runtime_status_from_error_codes(0, SIMPLER_ERROR_READY_QUEUE_OVERFLOW), -SIMPLER_ERROR_READY_QUEUE_OVERFLOW
    );
    EXPECT_EQ(runtime_status_from_error_code(-104), -104);
}

#ifdef SIMPLER_STALL_DETAIL_RUNNING_STALLED
// The stall sub-class already had a name table; keep it and the error table consistent so a
// SCHEDULER_TIMEOUT annotation and its sub_class= line cannot disagree.
TEST(RuntimeErrorNames, StallDetailStillNamed) {
    EXPECT_STREQ(stall_detail_name(SIMPLER_STALL_DETAIL_RUNNING_STALLED), "S1:running-stalled");
    EXPECT_STREQ(stall_detail_name(SIMPLER_STALL_DETAIL_UNKNOWN), "unknown:accounting/corruption");
}
#endif

// ---------------------------------------------------------------------------
// ACL / RT codes (host side)
// ---------------------------------------------------------------------------

// The codes conftest treats as device-poisoning, plus the ones the onboard rules doc triages.
// If a code is worth branching on, it is worth naming in the log.
constexpr int32_t kKnownAclCodes[] = {
    SIMPLER_DEVICE_UNUSABLE, 107022, 207001, 507000, 507014, 507015, 507017, 507018, 507046, 507899,
};

TEST(AclErrorNames, KnownCodesHaveNameDescAndHint) {
    for (int32_t rc : kKnownAclCodes) {
        ASSERT_NE(acl_error_name(rc), nullptr) << "rc " << rc << " is missing from the name table";
        EXPECT_FALSE(is_blank(acl_error_desc(rc))) << "rc " << rc << " has no description";
        EXPECT_FALSE(is_blank(acl_error_hint(rc))) << "rc " << rc << " has no triage hint";
    }
}

// 207001 is ACL_ERROR_RT_MEMORY_ALLOCATION per CANN's rt_error_codes.h -- not the "AICore
// launch failure" that this repo's comments long claimed. Pin the authoritative names so the
// log cannot re-inherit the folklore.
TEST(AclErrorNames, NamesMatchCann) {
    EXPECT_STREQ(acl_error_name(207001), "ACL_ERROR_RT_MEMORY_ALLOCATION");
    EXPECT_STREQ(acl_error_name(507000), "ACL_ERROR_RT_INTERNAL_ERROR");
    EXPECT_STREQ(acl_error_name(507018), "ACL_ERROR_RT_AICPU_EXCEPTION");
    EXPECT_STREQ(acl_error_name(507046), "ACL_ERROR_RT_STREAM_SYNC_TIMEOUT");
    EXPECT_STREQ(acl_error_name(507899), "ACL_ERROR_RT_DRV_INTERNAL_ERROR");
}

TEST(AclErrorNames, UnknownCodeIsNotGuessedAt) {
    for (int32_t rc : {0, 1, 507019, 600000}) {
        EXPECT_EQ(acl_error_name(rc), nullptr) << "rc " << rc;
        EXPECT_EQ(acl_error_desc(rc), nullptr) << "rc " << rc;
        EXPECT_EQ(acl_error_hint(rc), nullptr) << "rc " << rc;
    }
}

TEST(AclErrorNames, PredicatesClassifyOomAndDeviceResetCodes) {
    EXPECT_TRUE(acl_error_is_oom(207001));
    for (int32_t rc : {0, -12, SIMPLER_DEVICE_UNUSABLE, 107022, 507000, 507899, 600000}) {
        EXPECT_FALSE(acl_error_is_oom(rc)) << "rc " << rc;
    }

    constexpr int32_t kResetCodes[] = {107022, 507000, 507014, 507015, 507017, 507018, 507046, 507899};
    for (int32_t rc : kResetCodes) {
        EXPECT_TRUE(acl_error_requires_device_reset(rc)) << "rc " << rc;
        EXPECT_FALSE(acl_error_is_oom(rc)) << "rc " << rc;
    }
    for (int32_t rc : {0, -12, SIMPLER_DEVICE_UNUSABLE, 207001, 1, 507019, 600000}) {
        EXPECT_FALSE(acl_error_requires_device_reset(rc)) << "rc " << rc;
    }
}

TEST(AclErrorNames, RetryableCapacityPredicateAndReleaseOutcomeStopOnReset) {
    EXPECT_TRUE(acl_error_is_retryable_capacity_failure(207001));
    EXPECT_TRUE(acl_error_is_retryable_capacity_failure(0));
    EXPECT_TRUE(acl_error_is_retryable_capacity_failure(-12));
    EXPECT_TRUE(acl_error_is_retryable_capacity_failure(-44));
    for (int32_t rc : {107000, 107001, 107022, 507000, 507014, 507015, 507017, 507018, 507046, 507899, 600000}) {
        EXPECT_FALSE(acl_error_is_retryable_capacity_failure(rc)) << "rc " << rc;
    }

    simpler::DeviceReleaseOutcome early_reset;
    EXPECT_FALSE(early_reset.record(507899));
    EXPECT_TRUE(early_reset.has_reset());
    EXPECT_EQ(early_reset.first_error, 507899);
    EXPECT_EQ(early_reset.reset_error, 507899);
    EXPECT_EQ(early_reset.error_or_reset(), 507899);

    simpler::DeviceReleaseOutcome late_reset;
    EXPECT_TRUE(late_reset.record(-44));
    EXPECT_FALSE(late_reset.has_reset());
    EXPECT_FALSE(late_reset.record(507899));
    EXPECT_TRUE(late_reset.has_reset());
    EXPECT_EQ(late_reset.first_error, -44);
    EXPECT_EQ(late_reset.reset_error, 507899);
    EXPECT_EQ(late_reset.error_or_reset(), 507899);
    EXPECT_EQ(late_reset.first_or_reset(), -44);

    simpler::DeviceReleaseOutcome merged;
    EXPECT_TRUE(merged.record(-45));
    EXPECT_FALSE(merged.merge(late_reset));
    EXPECT_EQ(merged.first_error, -45);
    EXPECT_EQ(merged.reset_error, 507899);
    EXPECT_EQ(merged.error_or_reset(), 507899);
}

}  // namespace
