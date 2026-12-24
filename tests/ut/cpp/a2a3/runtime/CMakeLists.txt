# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
#
# Tests for the parts of src/a2a3/runtime/ that every runtime carries, so a
# case here is declared once for each of them.
macro(a2a3_runtime_case src)
    hbg_case(${src} ARCHS a2a3 ${ARGN})
    tmr_case(${src} ARCHS a2a3 ${ARGN})
endmacro()

# The scheduler owns retirement; this sink records calls at the platform boundary.
if(APPLE)
    set(_retirement_gc_link_option -Wl,-dead_strip)
else()
    set(_retirement_gc_link_option -Wl,--gc-sections)
endif()
# Compile the shared cases and the matching runtime's cases into the same
# executable. The subdirectory globs must not build either source a second time.
simpler_ut_exclude_case(host_build_graph/test_scheduler_retirement.cpp)
simpler_ut_exclude_case(tensormap_and_ringbuffer/test_scheduler_retirement.cpp)
a2a3_runtime_case(test_scheduler_retirement.cpp NO_OBJS
    SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/@runtime_full@/test_scheduler_retirement.cpp
        ${SIMPLER_SRC}/a2a3/runtime/@runtime_full@/runtime/scheduler/scheduler_cold_path.cpp
        ${SIMPLER_SRC}/common/platform/shared/aicpu/aicpu_device_config.cpp
    LINK a2a3_ut_support
    DEFINES SIMPLER_DFX=0
    COMPILE_OPTIONS -ffunction-sections -fdata-sections
    LINK_OPTIONS ${_retirement_gc_link_option}
    TIMEOUT 20)
target_sources(test_a2a3_tmr_scheduler_retirement PRIVATE
    ${SIMPLER_SRC}/common/tensormap_and_ringbuffer/aicpu/scheduler_failure.cpp
    ${A2A3_RUNTIME_DIR}/shared/runtime.cpp)
target_include_directories(test_a2a3_hbg_scheduler_retirement PRIVATE
    ${SIMPLER_SRC}/a2a3/runtime/host_build_graph)
target_sources(test_a2a3_hbg_scheduler_retirement PRIVATE
    ${HBG_COMMON_SHARED_DIR}/runtime.cpp
    ${HBG_RUNTIME_DIR}/scheduler/scheduler_dispatch.cpp
    ${HBG_RUNTIME_DIR}/scheduler/graph_materializer.cpp
    ${HBG_RUNTIME_DIR}/scheduler/scheduler_completion.cpp
    ${SIMPLER_SRC}/common/host_build_graph/device/graph_execution.cpp
    ${SIMPLER_SRC}/common/platform/shared/aicpu/device_phase_aicpu.cpp
    ${SIMPLER_SRC}/common/platform/shared/aicpu/device_run_result_base_aicpu.cpp
    ${SIMPLER_SRC}/common/platform/sim/aicpu/cache_ops.cpp
    ${SIMPLER_SRC}/common/platform/shared/aicpu/platform_entry_args.cpp
    ${SIMPLER_SRC}/common/platform/sim/aicpu/platform_aicpu_affinity.cpp
    ${SIMPLER_SRC}/a2a3/platform/sim/aicpu/inner_platform_regs.cpp)

# NO_OBJS: this case compiles platform/shared/aicpu/platform_regs.cpp, and the
# runtime object libraries carry support/platform_regs_stub.cpp, which defines the
# same get_reg_ptr. It takes the include contract from those libraries' arch and
# runtime instead, and names the AICore executor of the runtime it is built for.
#
# TIMEOUT: the case waits on retirement and then joins the worker. A protocol
# regression leaves the retirement it waits for unpublished, so the assertion is
# never reached and the worker never exits — a hang, not a failure. Twenty
# seconds bounds it well under ctest's default, which is what keeps a local
# `ctest` from stopping there indefinitely.
set(RETIREMENT_SOURCES
    ${SIMPLER_SRC}/a2a3/platform/shared/aicpu/platform_regs.cpp
    ${SIMPLER_SRC}/a2a3/platform/sim/aicpu/inner_platform_regs.cpp
    ${SIMPLER_SRC}/common/platform/sim/aicpu/device_time.cpp
    ${SIMPLER_SRC}/common/platform/sim/aicpu/cache_ops.cpp)
set(RETIREMENT_INCLUDES
    ${SIMPLER_SRC}/a2a3/platform/sim/aicore
    ${SIMPLER_SRC}/common/platform/sim/aicpu)

hbg_case(test_aicore_retirement.cpp ARCHS a2a3 NO_OBJS TIMEOUT 20
    SOURCES  ${SIMPLER_SRC}/a2a3/runtime/host_build_graph/aicore/aicore_executor.cpp
             ${SIMPLER_SRC}/a2a3/runtime/host_build_graph/runtime/scheduler/scheduler_completion.cpp
             ${RETIREMENT_SOURCES}
    INCLUDES ${RETIREMENT_INCLUDES}
    DEFINES  SIMPLER_DFX=0
    COMPILE_OPTIONS -ffunction-sections -fdata-sections
    LINK_OPTIONS ${_retirement_gc_link_option})
tmr_case(test_aicore_retirement.cpp ARCHS a2a3 NO_OBJS TIMEOUT 20
    SOURCES  ${SIMPLER_SRC}/a2a3/runtime/tensormap_and_ringbuffer/aicore/aicore_executor.cpp
             ${SIMPLER_SRC}/a2a3/runtime/tensormap_and_ringbuffer/runtime/scheduler/scheduler_completion.cpp
             ${RETIREMENT_SOURCES}
    INCLUDES ${RETIREMENT_INCLUDES}
    DEFINES  SIMPLER_DFX=0
    COMPILE_OPTIONS -ffunction-sections -fdata-sections
    LINK_OPTIONS ${_retirement_gc_link_option})

# Observe the real executor's polling branch without adding product test hooks.
# GNU ld wrapping is available on the Linux CPU-test runners.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    foreach(target IN ITEMS test_a2a3_tmr_scheduler_retirement test_a2a3_hbg_scheduler_retirement)
        target_link_options(${target} PRIVATE -Wl,--wrap=sched_yield)
    endforeach()
    foreach(target IN ITEMS test_a2a3_tmr_aicore_retirement test_a2a3_hbg_aicore_retirement)
        target_link_options(
            ${target} PRIVATE -Wl,--wrap=sched_yield -Wl,--wrap=_Z16reg_load_acquirePVKj -Wl,--wrap=_Z17get_sys_cnt_aicpuv
        )
    endforeach()
endif()

simpler_ut_glob_cases(a2a3_runtime_case)

# ---------------------------------------------------------------------------
# host_build_graph
# ---------------------------------------------------------------------------

add_subdirectory(host_build_graph)
add_subdirectory(tensormap_and_ringbuffer)
