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
#include <gtest/gtest.h>

#include "runtime_status/run_error.h"

namespace {

using simpler::runtime_status::ExecutionFailure;
using simpler::runtime_status::ProgramError;
using simpler::runtime_status::select_prepare_error;

TEST(RunError, FailedRollbackInvalidatesRetryButPreservesAProgramFailure) {
    constexpr int controls[] = {
        0, PTO_RUNTIME_ERR_PREPARED_INCOMPATIBLE, SIMPLER_RUNTIME_ERR_RESOURCE_WAIT,
        SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL
    };
    for (int rc : controls) {
        SCOPED_TRACE(rc);
        EXPECT_EQ(select_prepare_error(true, rc, 0), rc);
        EXPECT_EQ(select_prepare_error(true, rc, -919, -920), -919);
        EXPECT_EQ(select_prepare_error(true, rc, 0, -920), -920);
    }
    EXPECT_EQ(select_prepare_error(true, -4311, -919, -920), -4311);
    EXPECT_EQ(select_prepare_error(false, -4311, -919, -920), -919);
    EXPECT_EQ(select_prepare_error(false, -4311, 0, -920), -920);
    EXPECT_EQ(select_prepare_error(false, -4311, 0, 0, -921), -4311);
    EXPECT_EQ(select_prepare_error(true, 0, 0, 0, -921), -921);

    // Fatal late reclamation invalidates retry-control and non-local prepare
    // responses while preserving a genuine local Program primary error.
    for (int rc : controls) {
        SCOPED_TRACE(rc);
        EXPECT_EQ(select_prepare_error(true, rc, 0, 0, 507899), 507899);
    }
    EXPECT_EQ(select_prepare_error(true, -4311, 0, 0, 507899), -4311);
    EXPECT_EQ(select_prepare_error(false, -4311, 0, 0, 507899), 507899);
    EXPECT_EQ(select_prepare_error(false, 507018, 0, 0, 507899), 507018);
}

TEST(RunError, OnlyTheCompletionEventCanAuthorizeReplacingAWaitError) {
    const DeviceRunTerminal failed{DeviceRunTerminalState::Failed, -200302, DeviceRunCodeSource::Header};
    for (int event_rc : {0, 507000, 507018, 507046, 507047}) {
        SCOPED_TRACE(event_rc);
        ProgramError error{507018, ExecutionFailure::DeviceDrain};
        error.select_device_failure(failed, "run", event_rc);
        const auto result = error.report(-919);
        EXPECT_EQ(result.code, -200302);
        EXPECT_TRUE(result.device_failure);
        EXPECT_EQ(result.replace_wait_error, event_rc == 507018);
    }
}

TEST(RunError, NoFailedVerdictKeepsTheExecutionError) {
    for (auto state : {DeviceRunTerminalState::Undecided, DeviceRunTerminalState::Succeeded}) {
        ProgramError error{507018, ExecutionFailure::DeviceDrain};
        error.select_device_failure(DeviceRunTerminal{state}, "run", 507018);
        const auto result = error.report(-919);
        EXPECT_EQ(result.code, 507018);
        EXPECT_FALSE(result.device_failure);
        EXPECT_FALSE(result.replace_wait_error);
    }
}

TEST(RunError, LaunchFailureSurvivesDeviceAndCleanupFailures) {
    ProgramError error{-763, ExecutionFailure::Launch};
    error.select_device_failure({DeviceRunTerminalState::Failed, -200302, DeviceRunCodeSource::Header}, "run", 507018);
    const auto result = error.report(-4324);
    EXPECT_EQ(result.code, -763);
    EXPECT_FALSE(result.device_failure);
    EXPECT_FALSE(result.replace_wait_error);
}

TEST(RunError, BlockingRunReservesRetryStatusesForHostControl) {
    for (int rc : {SIMPLER_RUNTIME_ERR_RESOURCE_WAIT, SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE}) {
        SCOPED_TRACE(rc);
        EXPECT_EQ(simpler::runtime_status::blocking_run_status({rc, 1, 0}, 507018), PTO_RUNTIME_ERR_INTERNAL);
        EXPECT_EQ(simpler::runtime_status::blocking_run_status({rc, 0, 0}, 507018), rc);
    }
    EXPECT_EQ(simpler::runtime_status::blocking_run_status({}, -763), -763);
}

TEST(RunError, NoProgramFailureKeepsTheFirstCleanupError) {
    ProgramError error{};
    error.select_device_failure({DeviceRunTerminalState::Failed, -200302, DeviceRunCodeSource::Header}, "run", 507018);
    const auto result = error.report(-919);
    EXPECT_EQ(result.code, -919);
    EXPECT_FALSE(result.device_failure);
    EXPECT_FALSE(result.replace_wait_error);
    EXPECT_EQ(error.report(0).code, 0);
}

}  // namespace
