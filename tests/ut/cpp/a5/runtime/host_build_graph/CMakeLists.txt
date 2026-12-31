# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
#
# Tests for src/a5/runtime/host_build_graph/.
#
# The arch is this directory's, so no case here states it.
macro(a5_hbg_case src)
    hbg_case(${src} ARCHS a5 ${ARGN})
endmacro()

# These cases share the native admission transport and its allocation hooks.
target_sources(test_a5_hbg_native_admission PRIVATE test_hbg_capture_metadata.cpp test_calendar_sample_service.cpp)
simpler_ut_exclude_case(test_hbg_capture_metadata.cpp)
simpler_ut_exclude_case(test_calendar_sample_service.cpp)

a5_hbg_case(test_dma_workspace.cpp NO_OBJS LINK a5_ut_support TIMEOUT 20
    INCLUDES_BEFORE ${CMAKE_CURRENT_SOURCE_DIR}/support/prefetch
    INCLUDES ${A5_HBG_DIR}/aicpu ${SIMPLER_REPO_ROOT}/examples/a5/host_build_graph/prefetch_full_width/kernels/aiv
    SOURCES ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/aicpu_device_config.cpp
    DEFINES __CPU_SIM)

a5_hbg_case(test_hbg_args_dump_service.cpp
    INCLUDES ${A5_HBG_DIR}/aicpu ${A5_HBG_DIR}/host
    SOURCES
        ${HBG_COMMON_SHARED_DIR}/runtime.cpp
        ${HBG_COMMON_SHARED_DIR}/shared_memory.cpp
        ${SIMPLER_REPO_ROOT}/src/common/host_build_graph/aicpu/args_dump_service.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/args_dump_aicpu.cpp)

a5_hbg_case(test_hbg_task_image.cpp
    INCLUDES ${A5_HBG_DIR}/aicpu
    SOURCES ${SIMPLER_SRC}/common/host_build_graph/shared/shared_memory.cpp)

a5_hbg_case(test_hbg_ccu_completion.cpp NO_OBJS LINK a5_ut_support TIMEOUT 20
    SOURCES ${HBG_COMMON_SHARED_DIR}/runtime.cpp)

a5_hbg_case(test_hbg_calendar_execution.cpp NO_OBJS TIMEOUT 20
    SOURCES ${A5_HBG_CALENDAR_SOURCES} test_hbg_calendar_profile_events.cpp ${HOST_LOG_TEST_SOURCES}
        ${SIMPLER_COMMON_PLATFORM_DIR}/sim/aicpu/cache_ops.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/sim/aicpu/device_time.cpp
    INCLUDES ${A5_HBG_DIR} ${A5_HBG_DIR}/aicore ${SIMPLER_SRC}/a5/platform/sim/aicore
    DEFINES __CPU_SIM)

a5_hbg_case(test_hbg_calendar_scalar_memory.cpp NO_OBJS TIMEOUT 20
    SOURCES scalar_memory_unprofiled.cpp test_urma_completion.cpp test_urma_requests.cpp
    INCLUDES ${A5_HBG_DIR} ${A5_HBG_DIR}/aicore ${SIMPLER_SRC}/a5/platform/sim/aicore
    DEFINES __CPU_SIM)

a5_hbg_case(test_hbg_calendar_phases.cpp ORCH TIMEOUT 20
    SOURCES ${A5_HBG_CALENDAR_SOURCES} test_hbg_range_calendar_cache.cpp
        ${SIMPLER_SRC}/common/host_build_graph/device/graph_execution.cpp ${HOST_LOG_TEST_SOURCES}
    INCLUDES ${A5_HBG_DIR})

a5_hbg_case(test_hbg_calendar_tp8.cpp NO_OBJS TIMEOUT 120
    SOURCES ${A5_HBG_CALENDAR_SOURCES} ${HOST_LOG_TEST_SOURCES}
    INCLUDES ${A5_HBG_DIR})

# Count planner entries only in the tests that verify zero work on cache hits.
target_compile_definitions(test_a5_hbg_calendar_phases PRIVATE SIMPLER_HBG_CALENDAR_TEST_STATS=1)
target_compile_definitions(test_a5_hbg_bind_ledger PRIVATE SIMPLER_HBG_CALENDAR_TEST_STATS=1)

a5_hbg_case(test_hbg_scheduler_contracts.cpp
    INCLUDES ${A5_HBG_DIR}/aicpu)

a5_hbg_case(test_hbg_nonce_exit.cpp NO_OBJS TIMEOUT 20
    SOURCES
        ${A5_HBG_DIR}/aicore/entry.cpp
        ${A5_HBG_DIR}/aicore/profiled.cpp
        ${A5_HBG_DIR}/aicore/task_profiled.cpp
        ${A5_HBG_DIR}/aicore/unprofiled.cpp
        ${SIMPLER_SRC}/a5/platform/shared/aicpu/platform_regs.cpp
        ${SIMPLER_SRC}/a5/platform/sim/aicpu/inner_platform_regs.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/sim/aicpu/device_time.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/sim/aicpu/cache_ops.cpp
    INCLUDES ${SIMPLER_SRC}/a5/platform/sim/aicore ${SIMPLER_COMMON_PLATFORM_DIR}/sim/aicpu
    COMPILE_OPTIONS -include ${CMAKE_CURRENT_SOURCE_DIR}/nonce_exit_poll.h)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Use the simulator spin hint so the wait tests can advance CQEs between polls.
    target_include_directories(test_a5_hbg_calendar_execution PRIVATE ${SIMPLER_COMMON_PLATFORM_DIR}/sim/aicpu)
    target_link_options(test_a5_hbg_calendar_execution PRIVATE -Wl,--wrap=sched_yield)
endif()

if(APPLE)
    set(_gc_link_option -Wl,-dead_strip)
else()
    set(_gc_link_option -Wl,--gc-sections)
endif()

# The register-layer tests exercise the ACK and release sequence. This case
# exercises selection and retirement of its owners.
a5_hbg_case(test_hbg_retirement_wiring.cpp TIMEOUT 30
    INCLUDES ${A5_HBG_DIR}/aicpu
    SOURCES
        ${A5_HBG_DIR}/aicpu/aicore_lifecycle.cpp
        ${HBG_COMMON_SHARED_DIR}/runtime.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/chip_swimlane_collector_aicpu.cpp
        ${SIMPLER_SRC}/a5/platform/shared/aicpu/pmu_collector_aicpu.cpp
    COMPILE_OPTIONS -ffunction-sections -fdata-sections
    LINK_OPTIONS ${_gc_link_option})

a5_hbg_case(test_hbg_submit_poison.cpp ORCH)
a5_hbg_case(test_hbg_graph_submit_contract.cpp
    SOURCES ${SIMPLER_SRC}/common/host_build_graph/host/orchestration/orch_binding.cpp)

a5_hbg_case(test_hbg_calendar_late_aicore_error.cpp TIMEOUT 20
    INCLUDES ${A5_HBG_DIR}/aicpu
    SOURCES
        ${A5_HBG_DIR}/aicpu/steps.cpp
        ${A5_HBG_DIR}/aicpu/aicore_lifecycle.cpp
        ${SIMPLER_REPO_ROOT}/src/common/host_build_graph/aicpu/args_dump_service.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/args_dump_aicpu.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/aicpu_device_config.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/platform_entry_args.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/chip_swimlane_collector_aicpu.cpp
        ${SIMPLER_SRC}/a5/platform/shared/aicpu/core_swimlane_collector_aicpu.cpp
        ${SIMPLER_SRC}/a5/platform/shared/aicpu/pmu_collector_aicpu.cpp
        ${SIMPLER_SRC}/a5/platform/shared/aicpu/platform_regs.cpp
        ${SIMPLER_SRC}/a5/platform/sim/aicpu/inner_platform_regs.cpp
        ${HBG_COMMON_SHARED_DIR}/runtime.cpp
        ${SIMPLER_SRC}/common/host_build_graph/device/graph_execution.cpp
    COMPILE_OPTIONS -ffunction-sections -fdata-sections
    LINK_OPTIONS ${_gc_link_option})

a5_hbg_case(test_urma_requests_cube.cpp NO_OBJS TIMEOUT 20
    INCLUDES ${SIMPLER_SRC}/a5/platform/sim/aicore
    DEFINES __CPU_SIM __DAV_CUBE__)

simpler_ut_glob_cases(a5_hbg_case)
