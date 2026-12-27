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

a5_platform_case(test_core_swimlane_trace_decoder.cpp
    SOURCES ${SIMPLER_SRC}/a5/platform/shared/host/core_swimlane_trace_records.cpp)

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

a5_platform_case(test_aicore_retirement.cpp
    SOURCES
        ${SIMPLER_SRC}/a5/platform/shared/aicpu/platform_regs.cpp
        ${SIMPLER_SRC}/a5/platform/sim/aicpu/inner_platform_regs.cpp
        ${SIMPLER_SRC}/common/platform/sim/aicpu/device_time.cpp
        ${SIMPLER_SRC}/common/platform/sim/aicpu/cache_ops.cpp
        ${HOST_LOG_TEST_SOURCES}
    INCLUDES ${SIMPLER_SRC}/common/platform/sim/aicpu)
set_tests_properties(test_a5_aicore_retirement PROPERTIES TIMEOUT 20)

a5_platform_case(test_core_swimlane_aicpu_lifecycle.cpp
    SOURCES ${SIMPLER_SRC}/a5/platform/shared/aicpu/core_swimlane_collector_aicpu.cpp
        ${SIMPLER_SRC}/common/platform/sim/aicpu/device_time.cpp
        ${SIMPLER_SRC}/common/platform/sim/aicpu/cache_ops.cpp
        ${HOST_LOG_TEST_SOURCES}
    INCLUDES ${SIMPLER_SRC}/common/platform/sim/aicpu)
add_library(core_swimlane_test_hal SHARED support/core_swimlane_capture/hal_fixture.cpp)
set_target_properties(core_swimlane_test_hal PROPERTIES OUTPUT_NAME ascend_hal SUFFIX ".so"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/core_swimlane_test_driver")
a5_platform_case(test_core_swimlane_collector.cpp
    SOURCES
        test_core_swimlane_retained_runs.cpp
        ${CMAKE_SOURCE_DIR}/support/chip_run_allocation_fault.cpp
        ${SIMPLER_SRC}/a5/platform/shared/host/core_swimlane_retained_runs.cpp
        ${SIMPLER_SRC}/a5/platform/shared/host/core_swimlane_collector.cpp
        ${CMAKE_SOURCE_DIR}/common/platform/support/profiling_copy_fault.cpp
        ${SIMPLER_SRC}/common/platform/sim/aicpu/device_time.cpp
        ${HOST_LOG_TEST_SOURCES}
    INCLUDES_BEFORE ${CMAKE_SOURCE_DIR}/support/kernel_args
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/support/core_swimlane_capture
    LINK core_swimlane_test_hal ${CMAKE_DL_LIBS})
if(APPLE)
    set(core_swimlane_test_library_path DYLD_LIBRARY_PATH)
else()
    set(core_swimlane_test_library_path LD_LIBRARY_PATH)
endif()
set_tests_properties(test_a5_core_swimlane_collector PROPERTIES ENVIRONMENT
    "${core_swimlane_test_library_path}=$<TARGET_FILE_DIR:core_swimlane_test_hal>:$ENV{${core_swimlane_test_library_path}}")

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
    INCLUDES ${SIMPLER_COMMON_PLATFORM_DIR}/onboard/host ${SIMPLER_SRC}/common/worker)
set_tests_properties(test_a5_calendar_fault_recovery PROPERTIES TIMEOUT 20)

a5_platform_case(test_host_domain_registration.cpp
    INCLUDES ${A5_ONBOARD_HOST_DIR})
if(UNIX AND NOT APPLE)
    target_link_libraries(test_a5_host_domain_registration PRIVATE rt)
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    simpler_ut_add_target(NAME test_a5_hbg_run_wall_entry ARCH a5 RUNTIME host_build_graph TIER aicpu
        SOURCES test_hbg_run_wall_entry.cpp
            ${SIMPLER_SRC}/a5/platform/onboard/aicpu/kernel.cpp
            ${SIMPLER_SRC}/a5/platform/shared/aicpu/platform_regs.cpp
            ${SIMPLER_SRC}/a5/platform/sim/aicpu/inner_platform_regs.cpp
            ${SIMPLER_SRC}/a5/platform/shared/aicpu/pmu_collector_aicpu.cpp
            ${SIMPLER_COMMON_PLATFORM_DIR}/onboard/aicpu/platform_aicpu_affinity.cpp
            ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/platform_entry_args.cpp
            ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/aicpu_device_config.cpp
            ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/args_dump_aicpu.cpp
            ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/chip_swimlane_collector_aicpu.cpp
            ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/dep_gen_collector_aicpu.cpp
            ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/device_phase_aicpu.cpp
        OBJS a5_hbg_objs
        INCLUDES_BEFORE ${CMAKE_CURRENT_SOURCE_DIR}/support/core_swimlane_capture
        COMPILE_OPTIONS -ffunction-sections -fdata-sections
        LINK_OPTIONS -Wl,--gc-sections -Wl,--wrap=sched_getcpu
        TIMEOUT 15)

    add_library(ccu_native_test_module SHARED support/ccu_native_test_module.cpp)
    target_include_directories(ccu_native_test_module PRIVATE
        ${SIMPLER_SRC}/a5/platform/include ${SIMPLER_SRC}/common)
    add_library(ccu_native_test_module_other SHARED support/ccu_native_test_module.cpp)
    target_include_directories(ccu_native_test_module_other PRIVATE
        ${SIMPLER_SRC}/a5/platform/include ${SIMPLER_SRC}/common)
    target_compile_definitions(ccu_native_test_module_other PRIVATE CCU_TEST_ENTRY_RESULT=33)

    a5_platform_case(test_ccu_native_module.cpp
        SOURCES ${SIMPLER_SRC}/a5/platform/shared/host/ccu/ccu_native_module.cpp
        LINK ccu_native_test_module ${CMAKE_DL_LIBS}
        DEPENDS ccu_native_test_module ccu_native_test_module_other)
    target_compile_definitions(test_a5_ccu_native_module PRIVATE
        CCU_TEST_OTHER_MODULE_PATH="$<TARGET_FILE:ccu_native_test_module_other>")
    set_target_properties(test_a5_ccu_native_module PROPERTIES ENABLE_EXPORTS ON)
else()
    simpler_ut_exclude_case(test_hbg_run_wall_entry.cpp)
    simpler_ut_exclude_case(test_ccu_native_module.cpp)
endif()

a5_platform_case(test_ccu_domain_registration.cpp
    SOURCES ${SIMPLER_SRC}/a5/platform/shared/host/ccu/ccu_domain_registration.cpp)

a5_platform_case(test_ccu_domain_owner.cpp
    SOURCES
        ${SIMPLER_SRC}/a5/platform/shared/host/ccu/ccu_domain_owner.cpp
        ${SIMPLER_SRC}/a5/platform/shared/host/ccu/ccu_run_lifecycle.cpp)

a5_platform_case(test_ccu_run_lifecycle.cpp
    SOURCES ${SIMPLER_SRC}/a5/platform/shared/host/ccu/ccu_run_lifecycle.cpp)

a5_platform_case(test_ccu_completion.cpp)

a5_platform_case(test_ccu_device_submission.cpp)

# URMA submit.h includes PTO URMA request types.
simpler_ut_includes(a5 tensormap_and_ringbuffer host _async_backend_pto)
get_property(_pto_root GLOBAL PROPERTY SIMPLER_UT_PTO_ISA_ROOT)
a5_platform_case(test_async_backends.cpp
    INCLUDES "${_pto_root}/include" "${_pto_root}/pkg_inc")

simpler_ut_glob_cases(a5_platform_case)
