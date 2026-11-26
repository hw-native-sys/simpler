# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
#
# Tests for src/a5/platform/.

set(A5_ONBOARD_HOST_DIR ${SIMPLER_SRC}/a5/platform/onboard/host)

# The arch is this directory's, so a case here names only what it covers and
# the target name picks the arch up from the mirror path.
macro(a5_platform_case src)
    string(REGEX REPLACE "^test_(.*)\\.cpp$" "\\1" _a5_platform_stem "${src}")
    simpler_ut_common_includes(a5 host _a5_platform_contract)
    simpler_ut_add_target(NAME test_a5_${_a5_platform_stem}
        SOURCES ${src}
        INCLUDES ${_a5_platform_contract}
        LABEL no_hardware ${ARGN})
endmacro()

a5_platform_case(test_l0_trace_decoder.cpp
    SOURCES ${SIMPLER_SRC}/a5/platform/shared/host/l0_trace_records.cpp)

# a5 CPU_TOPO fallback and affinity selection. Pure logic; packaged fallback
# entries enforce their own verified SoC, host-architecture and OCCUPY constraints.
a5_platform_case(test_aicpu_topology_fallback.cpp
    SOURCES ${A5_ONBOARD_HOST_DIR}/aicpu_affinity_select.cpp
    INCLUDES ${A5_ONBOARD_HOST_DIR}
    LINK ${CMAKE_DL_LIBS})
# The probe reads this table from beside its own binary.
add_custom_command(TARGET test_a5_aicpu_topology_fallback POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${A5_ONBOARD_HOST_DIR}/aicpu_cpu_topo_fallback.json"
        "$<TARGET_FILE_DIR:test_a5_aicpu_topology_fallback>/aicpu_cpu_topo_fallback.json"
)

# Only this test drives the retirement owner's clock and observes its MMIO reads.
add_library(a5_test_retirement_owner OBJECT ${SIMPLER_SRC}/a5/platform/shared/aicpu/platform_regs.cpp)
simpler_ut_common_includes(a5 aicpu retirement_owner_contract)
target_include_directories(a5_test_retirement_owner PRIVATE ${retirement_owner_contract})
target_compile_definitions(a5_test_retirement_owner PRIVATE
    read_reg=retirement_test_read_reg get_sys_cnt_aicpu=retirement_test_sys_cnt)
a5_platform_case(test_aicore_retirement.cpp
    OBJS a5_test_retirement_owner
    SOURCES
        ${SIMPLER_SRC}/a5/platform/sim/aicpu/inner_platform_regs.cpp
        ${SIMPLER_SRC}/common/platform/sim/aicpu/device_time.cpp
        ${SIMPLER_SRC}/common/platform/sim/aicpu/cache_ops.cpp
        ${HOST_LOG_TEST_SOURCES}
    INCLUDES ${SIMPLER_SRC}/common/platform/sim/aicpu)
set_tests_properties(test_a5_aicore_retirement PROPERTIES TIMEOUT 20)

a5_platform_case(test_l0_aicpu_lifecycle.cpp
    SOURCES ${SIMPLER_SRC}/a5/platform/shared/aicpu/l0_collector_aicpu.cpp)
add_library(l0_test_hal SHARED support/l0_capture/hal_fixture.cpp)
set_target_properties(l0_test_hal PROPERTIES OUTPUT_NAME ascend_hal SUFFIX ".so"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/l0_test_driver")
a5_platform_case(test_l0_capture_collector.cpp
    SOURCES
        ${SIMPLER_SRC}/a5/platform/shared/host/l0_capture_collector.cpp
        ${CMAKE_SOURCE_DIR}/common/platform/support/profiling_copy_fault.cpp
        ${SIMPLER_SRC}/common/platform/sim/aicpu/device_time.cpp
        ${HOST_LOG_TEST_SOURCES}
    INCLUDES_BEFORE ${CMAKE_SOURCE_DIR}/support/kernel_args
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/support/l0_capture
    LINK l0_test_hal ${CMAKE_DL_LIBS})
if(APPLE)
    set(l0_test_library_path DYLD_LIBRARY_PATH)
else()
    set(l0_test_library_path LD_LIBRARY_PATH)
endif()
set_tests_properties(test_a5_l0_capture_collector PROPERTIES ENVIRONMENT
    "${l0_test_library_path}=$<TARGET_FILE_DIR:l0_test_hal>:$ENV{${l0_test_library_path}}")

# The AICore half of the return gate: it compiles the real a5sim
# aicore/inner_kernel.h (so the sim include directory is on the path) and the
# same production platform_regs.cpp retire path as the case above, which is what
# publishes the gate the worker waits on.
a5_platform_case(test_return_gate_wait.cpp
    SOURCES
        ${SIMPLER_SRC}/a5/platform/shared/aicpu/platform_regs.cpp
        ${SIMPLER_SRC}/a5/platform/sim/aicpu/inner_platform_regs.cpp
        ${SIMPLER_SRC}/common/platform/sim/aicpu/device_time.cpp
        ${SIMPLER_SRC}/common/platform/sim/aicpu/cache_ops.cpp
        ${HOST_LOG_TEST_SOURCES}
    INCLUDES ${SIMPLER_SRC}/common/platform/sim/aicpu ${SIMPLER_SRC}/a5/platform/sim)
set_tests_properties(test_a5_return_gate_wait PROPERTIES TIMEOUT 20)

# The real sim wrapper is loaded and unloaded with each runtime's Runtime ABI.
# The executor is an identity-checking fixture; pthread key accounting uses
# the process's actual resource limit and calls the production wrapper.
foreach(runtime ${SIMPLER_RUNTIMES})
    simpler_runtime_tag(${runtime} runtime_tag)
    simpler_ut_includes(a5 ${runtime} host tls_contract)
    set(tls_fixture a5_${runtime_tag}_sim_tls_fixture)
    add_library(${tls_fixture} SHARED
        ${SIMPLER_SRC}/a5/platform/sim/aicore/kernel.cpp
        support/sim_aicore_tls_fixture.cpp)
    target_include_directories(${tls_fixture} PRIVATE
        ${tls_contract}
        ${SIMPLER_SRC}/a5/platform/sim/aicore)
    target_link_libraries(${tls_fixture} PRIVATE pthread ${CMAKE_DL_LIBS})
    simpler_ut_add_target(NAME test_a5_${runtime_tag}_sim_aicore_tls
        SOURCES test_sim_aicore_tls.cpp
        DEFINES SIM_TLS_FIXTURE_PATH="$<TARGET_FILE:${tls_fixture}>"
        LINK ${CMAKE_DL_LIBS}
        DEPENDS ${tls_fixture}
        LABEL no_hardware
        TIMEOUT 30)
endforeach()

a5_platform_case(test_calendar_fault_recovery.cpp
    INCLUDES ${A5_ONBOARD_HOST_DIR} ${SIMPLER_SRC}/common/worker)
set_tests_properties(test_a5_calendar_fault_recovery PROPERTIES TIMEOUT 20)

simpler_ut_glob_cases(a5_platform_case)
