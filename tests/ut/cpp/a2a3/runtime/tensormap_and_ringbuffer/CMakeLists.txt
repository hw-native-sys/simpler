# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
#
# Tests for src/a2a3/runtime/tensormap_and_ringbuffer/.

# Every case here covers this arch's tensormap_and_ringbuffer runtime.
macro(a2a3_tmr_case)
    tmr_case(${ARGV} ARCHS a2a3)
endmacro()

# #includes scope_stats_collector_aicpu.cpp into itself, reaching it by the same
# "aicpu/..." prefix as the header beside it. It therefore defines what the
# runtime library also carries, and takes the contract without the objects.
a2a3_tmr_case(test_scope_stats_collector.cpp NO_OBJS
    SOURCES  ${SIMPLER_SRC}/common/platform/shared/aicpu/device_run_result_base_aicpu.cpp
    LINK     @arch@_ut_support
    INCLUDES ${SIMPLER_SRC}/common/platform/shared)

# Exercise production entry/teardown with only hardware boundaries replaced.
set(_entry_cache_sources
    ${SIMPLER_SRC}/common/platform/shared/aicpu/platform_entry_args.cpp
    ${SIMPLER_SRC}/common/platform/shared/aicpu/aicpu_device_config.cpp
    ${SIMPLER_SRC}/common/platform/shared/aicpu/dep_gen_collector_aicpu.cpp
    ${SIMPLER_SRC}/common/platform/sim/aicpu/platform_aicpu_affinity.cpp)
a2a3_tmr_case(test_entry_cache_deinit.cpp NO_OBJS
    SOURCES ${_entry_cache_sources}
        ${A2A3_RUNTIME_DIR}/shared/runtime.cpp
        ${A2A3_RUNTIME_DIR}/shared/runtime_init.cpp
        ${A2A3_RUNTIME_DIR}/shared/shared_memory.cpp
        ${A2A3_RUNTIME_DIR}/shared/tensormap.cpp
        ${A2A3_RUNTIME_DIR}/orchestrator.cpp
        ${A2A3_RUNTIME_DIR}/scheduler/scheduler_cold_path.cpp
        ${SIMPLER_SRC}/common/tensormap_and_ringbuffer/aicpu/scheduler_failure.cpp
    INCLUDES ${SIMPLER_SRC}/a2a3/runtime/tensormap_and_ringbuffer
    DEFINES SIMPLER_DFX=0
    COMPILE_OPTIONS -ffunction-sections -fdata-sections
    LINK_OPTIONS ${_retirement_gc_link_option}
    LINK a2a3_ut_support ${CMAKE_DL_LIBS})
# Observe the diagnostic buffer at the platform retirement boundary.
a2a3_tmr_case(test_timeout_shutdown_dump.cpp NO_OBJS
    SOURCES ${SIMPLER_SRC}/common/tensormap_and_ringbuffer/aicpu/scheduler_failure.cpp
        ${A2A3_RUNTIME_DIR}/scheduler/scheduler_cold_path.cpp
        ${A2A3_RUNTIME_DIR}/shared/runtime.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/args_dump_aicpu.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/device_run_result_base_aicpu.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/chip_swimlane_collector_aicpu.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/device_phase_aicpu.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/sim/aicpu/platform_aicpu_affinity.cpp
    DEFINES SIMPLER_DFX=1
    COMPILE_OPTIONS -ffunction-sections -fdata-sections
    LINK_OPTIONS ${_retirement_gc_link_option}
    LINK a2a3_ut_support
    TIMEOUT 30)

a2a3_tmr_case(test_scheduler_swimlane.cpp NO_OBJS
    SOURCES ${SIMPLER_SRC}/common/tensormap_and_ringbuffer/aicpu/scheduler_failure.cpp
        ${A2A3_RUNTIME_DIR}/scheduler/scheduler_cold_path.cpp
        ${A2A3_RUNTIME_DIR}/scheduler/scheduler.cpp
        ${A2A3_RUNTIME_DIR}/shared/runtime.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/aicpu_device_config.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/args_dump_aicpu.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/device_run_result_base_aicpu.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/chip_swimlane_collector_aicpu.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/device_phase_aicpu.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/sim/aicpu/platform_aicpu_affinity.cpp
        ${SIMPLER_SRC}/a2a3/platform/shared/aicpu/pmu_collector_aicpu.cpp
        ${SIMPLER_SRC}/a2a3/platform/shared/aicpu/platform_regs.cpp
        ${SIMPLER_SRC}/a2a3/platform/sim/aicpu/inner_platform_regs.cpp
    DEFINES SIMPLER_DFX=1
    COMPILE_OPTIONS -ffunction-sections -fdata-sections
    LINK_OPTIONS ${_retirement_gc_link_option}
    LINK a2a3_ut_support
    TIMEOUT 30)

# Exercise DFX runtime switches and decoupled orchestrator overlap.
set(_head_init_sources
    ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/platform_entry_args.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/aicpu_device_config.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/dep_gen_collector_aicpu.cpp
    ${A2A3_RUNTIME_DIR}/shared/runtime.cpp
    ${A2A3_RUNTIME_DIR}/shared/runtime_init.cpp
    ${A2A3_RUNTIME_DIR}/shared/shared_memory.cpp
    ${A2A3_RUNTIME_DIR}/shared/tensormap.cpp
    ${A2A3_RUNTIME_DIR}/ring_buffer.cpp
    ${A2A3_RUNTIME_DIR}/runtime_core.cpp
    ${A2A3_RUNTIME_DIR}/orchestrator.cpp
    ${A2A3_RUNTIME_DIR}/scheduler/scheduler.cpp
    ${A2A3_RUNTIME_DIR}/scheduler/scheduler_cold_path.cpp
    ${A2A3_RUNTIME_DIR}/scheduler/scheduler_completion.cpp
    ${A2A3_RUNTIME_DIR}/scheduler/scheduler_dispatch.cpp
    ${SIMPLER_SRC}/common/tensormap_and_ringbuffer/aicpu/scheduler_failure.cpp
    ${SIMPLER_SRC}/a2a3/runtime/tensormap_and_ringbuffer/orchestration/common.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/args_dump_aicpu.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/chip_swimlane_collector_aicpu.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/device_phase_aicpu.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/device_run_result_base_aicpu.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/scope_stats_collector_aicpu.cpp
    ${SIMPLER_SRC}/a2a3/platform/shared/aicpu/pmu_collector_aicpu.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/onboard/aicpu/orch_so_file.cpp)
a2a3_tmr_case(test_head_init_handshake.cpp NO_OBJS
    SOURCES ${_head_init_sources}
    INCLUDES ${SIMPLER_SRC}/a2a3/runtime/tensormap_and_ringbuffer
        ${SIMPLER_SRC}/a2a3/runtime
    DEFINES SIMPLER_DFX=1
    COMPILE_OPTIONS -ffunction-sections -fdata-sections
    LINK_OPTIONS ${_retirement_gc_link_option}
    LINK a2a3_ut_support ${CMAKE_DL_LIBS}
    TIMEOUT 20)
a2a3_tmr_case(test_head_init_handshake_dfx0.cpp NO_OBJS
    SOURCES ${_head_init_sources}
    INCLUDES ${SIMPLER_SRC}/a2a3/runtime/tensormap_and_ringbuffer
        ${SIMPLER_SRC}/a2a3/runtime
    DEFINES SIMPLER_DFX=0
    COMPILE_OPTIONS -ffunction-sections -fdata-sections
    LINK_OPTIONS ${_retirement_gc_link_option}
    LINK a2a3_ut_support ${CMAKE_DL_LIBS}
    TIMEOUT 20)

# The onboard kernel entry uses Linux scheduling APIs.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    a2a3_tmr_case(test_entry_cache_projection.cpp NO_OBJS
        SOURCES ${_entry_cache_sources}
            ${SIMPLER_SRC}/a2a3/platform/onboard/aicpu/kernel.cpp
            ${SIMPLER_SRC}/a2a3/platform/sim/aicpu/inner_platform_regs.cpp
            ${SIMPLER_SRC}/a2a3/platform/shared/aicpu/platform_regs.cpp
            ${SIMPLER_SRC}/common/platform/shared/aicpu/args_dump_aicpu.cpp
            ${SIMPLER_SRC}/common/platform/shared/aicpu/chip_swimlane_collector_aicpu.cpp
            ${SIMPLER_SRC}/common/platform/shared/aicpu/scope_stats_collector_aicpu.cpp
            ${SIMPLER_SRC}/common/platform/shared/aicpu/device_phase_aicpu.cpp
            ${SIMPLER_SRC}/a2a3/platform/shared/aicpu/pmu_collector_aicpu.cpp
            ${SIMPLER_SRC}/a2a3/runtime/tensormap_and_ringbuffer/runtime/shared/runtime.cpp
            ${SIMPLER_SRC}/common/platform/shared/aicpu/device_run_result_base_aicpu.cpp
        DEFINES SIMPLER_DFX=0
        COMPILE_OPTIONS -ffunction-sections -fdata-sections
        LINK_OPTIONS ${_retirement_gc_link_option}
        LINK a2a3_ut_support)
else()
    simpler_ut_exclude_case(test_entry_cache_projection.cpp)
endif()

# Supply an event-controlled clock to exercise a failure during a real wait.
if(APPLE)
    set(_kernel_error_gc -Wl,-dead_strip)
else()
    set(_kernel_error_gc -Wl,--gc-sections)
endif()
get_target_property(_kernel_error_sources a2a3_tmr_objs SOURCES)
list(FILTER _kernel_error_sources EXCLUDE REGEX "device_time_stub.cpp$")
a2a3_tmr_case(test_kernel_error.cpp NO_OBJS
    SOURCES ${_kernel_error_sources}
        ${A2A3_RUNTIME_DIR}/scheduler/scheduler_cold_path.cpp
        ${SIMPLER_SRC}/a2a3/platform/sim/aicpu/inner_platform_regs.cpp
        ${SIMPLER_SRC}/a2a3/platform/shared/aicpu/platform_regs.cpp
        ${SIMPLER_SRC}/common/tensormap_and_ringbuffer/aicpu/scheduler_failure.cpp
        ${A2A3_RUNTIME_DIR}/scheduler/scheduler_completion.cpp
        ${A2A3_RUNTIME_DIR}/runtime_core.cpp
    LINK a2a3_ut_support
    DEFINES SIMPLER_DFX=0
    COMPILE_OPTIONS -ffunction-sections -fdata-sections
    LINK_OPTIONS ${_kernel_error_gc}
    TIMEOUT 30)

# Replace only the clock boundary to drive scalar waits deterministically.
if(APPLE)
    set(_scalar_gc_link_option -Wl,-dead_strip)
else()
    set(_scalar_gc_link_option -Wl,--gc-sections)
endif()
get_target_property(_scalar_sources a2a3_tmr_objs SOURCES)
list(FILTER _scalar_sources EXCLUDE REGEX "device_time_stub.cpp$")
a2a3_tmr_case(test_scalar_access_deps.cpp NO_OBJS
    SOURCES ${_scalar_sources} ${SIMPLER_SRC}/a2a3/runtime/tensormap_and_ringbuffer/runtime/runtime_core.cpp
    LINK a2a3_ut_support
    COMPILE_OPTIONS -ffunction-sections -fdata-sections
    LINK_OPTIONS ${_scalar_gc_link_option}
    TIMEOUT 20)

# Everything not named above is a plain case: one file, this runtime's whole
# object library, nothing else to say. Dropping a new test_*.cpp into this
# directory is all it takes — declaring one by hand above is what removes it
# from this sweep, so there is no separate list to keep in step.
simpler_ut_glob_cases(a2a3_tmr_case)
