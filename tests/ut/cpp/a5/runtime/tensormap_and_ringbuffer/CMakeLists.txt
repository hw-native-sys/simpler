# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
#
# Tests for src/a5/runtime/tensormap_and_ringbuffer/.

# Target names carry the a5_ prefix because the a2a3 targets and
# hierarchical/test_tensormap already own the bare names.

# Every case here covers this arch's tensormap_and_ringbuffer runtime.
macro(a5_tmr_case)
    tmr_case(${ARGV} ARCHS a5)
endmacro()

a5_tmr_case(test_ccu_completion.cpp NO_OBJS LINK a5_ut_support TIMEOUT 20
    SOURCES ${A5_RUNTIME_DIR}/shared/runtime.cpp)

a5_tmr_case(test_ready_queue_profiling.cpp
    NO_OBJS
    SOURCES
        ${A5_RUNTIME_DIR}/shared/runtime_init.cpp
        ${CMAKE_SOURCE_DIR}/support/device_time_stub.cpp
    DEFINES SIMPLER_DFX=1 SIMPLER_SCHED_PROFILING=1 SIMPLER_ORCH_PROFILING=1
    COMPILE_OPTIONS -ffunction-sections -fdata-sections
    LINK a5_ut_support
    TIMEOUT 20)
if(APPLE)
    target_link_options(test_a5_tmr_ready_queue_profiling PRIVATE -Wl,-dead_strip)
else()
    target_link_options(test_a5_tmr_ready_queue_profiling PRIVATE -Wl,--gc-sections)
endif()

a5_tmr_case(test_mix_spare_lane.cpp
    NO_OBJS
    SOURCES
        ${A5_RUNTIME_DIR}/ring_buffer.cpp
        ${A5_RUNTIME_DIR}/shared/shared_memory.cpp
        ${A5_RUNTIME_DIR}/shared/runtime_init.cpp
        ${A5_RUNTIME_DIR}/scheduler/scheduler.cpp
        ${A5_RUNTIME_DIR}/scheduler/scheduler_dispatch.cpp
        ${SIMPLER_SRC}/common/tensormap_and_ringbuffer/aicpu/scheduler_failure.cpp
        ${A5_RUNTIME_DIR}/scheduler/scheduler_completion.cpp
        ${SIMPLER_SRC}/common/platform/shared/aicpu/device_phase_aicpu.cpp
    DEFINES SIMPLER_DFX=0
    LINK a5_ut_support
    COMPILE_OPTIONS -ffunction-sections -fdata-sections
    TIMEOUT 30)
if(APPLE)
    target_link_options(test_a5_tmr_mix_spare_lane PRIVATE -Wl,-dead_strip)
else()
    target_link_options(test_a5_tmr_mix_spare_lane PRIVATE -Wl,--gc-sections)
endif()

# Exercise the executor through terminal publication with an observable platform retirement sink.
a5_tmr_case(test_scheduler_retirement.cpp NO_OBJS LINK a5_ut_support ${CMAKE_DL_LIBS}
    SOURCES
        ${SIMPLER_SRC}/a5/runtime/tensormap_and_ringbuffer/aicpu/aicpu_executor.cpp
        ${SIMPLER_SRC}/a5/runtime/tensormap_and_ringbuffer/orchestration/common.cpp
        ${A5_RUNTIME_DIR}/shared/runtime.cpp
        ${A5_RUNTIME_DIR}/shared/runtime_init.cpp
        ${A5_RUNTIME_DIR}/shared/shared_memory.cpp
        ${A5_RUNTIME_DIR}/shared/tensormap.cpp
        ${A5_RUNTIME_DIR}/runtime_core.cpp
        ${A5_RUNTIME_DIR}/ring_buffer.cpp
        ${A5_RUNTIME_DIR}/orchestrator.cpp
        ${A5_RUNTIME_DIR}/scheduler/scheduler.cpp
        ${A5_RUNTIME_DIR}/scheduler/scheduler_cold_path.cpp
        ${A5_RUNTIME_DIR}/scheduler/scheduler_dispatch.cpp
        ${A5_RUNTIME_DIR}/scheduler/scheduler_completion.cpp
        ${SIMPLER_SRC}/common/tensormap_and_ringbuffer/aicpu/scheduler_failure.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/aicpu_device_config.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/device_run_result_base_aicpu.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/dep_gen_collector_aicpu.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/platform_entry_args.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/sim/aicpu/platform_aicpu_affinity.cpp
        ${CMAKE_SOURCE_DIR}/support/device_time_stub.cpp
    DEFINES SIMPLER_DFX=0
    COMPILE_OPTIONS -ffunction-sections -fdata-sections
    TIMEOUT 20)
if(APPLE)
    target_link_options(test_a5_tmr_scheduler_retirement PRIVATE -Wl,-dead_strip)
else()
    target_link_options(test_a5_tmr_scheduler_retirement PRIVATE -Wl,--gc-sections)
endif()

# Exercise the failed submission slab through the real FIN completion path.
a5_tmr_case(test_urma_completion_kernel.cpp
    SOURCES
        ${A5_RUNTIME_DIR}/scheduler/scheduler_cold_path.cpp
        ${SIMPLER_SRC}/a5/platform/sim/aicpu/inner_platform_regs.cpp
        ${SIMPLER_SRC}/a5/platform/shared/aicpu/platform_regs.cpp
        ${SIMPLER_SRC}/common/tensormap_and_ringbuffer/aicpu/scheduler_failure.cpp
        ${A5_RUNTIME_DIR}/scheduler/scheduler_completion.cpp
        ${SIMPLER_SRC}/common/platform/shared/aicpu/chip_swimlane_collector_aicpu.cpp
        ${SIMPLER_SRC}/a5/platform/shared/aicpu/pmu_collector_aicpu.cpp
    COMPILE_OPTIONS -ffunction-sections -fdata-sections)
if(APPLE)
    target_link_options(test_a5_tmr_urma_completion_kernel PRIVATE -Wl,-dead_strip)
else()
    target_link_options(test_a5_tmr_urma_completion_kernel PRIVATE -Wl,--gc-sections)
endif()

# These cases supply their own controlled clock.
if(APPLE)
    set(_clock_gc_link_option -Wl,-dead_strip)
else()
    set(_clock_gc_link_option -Wl,--gc-sections)
endif()
get_target_property(_clock_sources a5_tmr_objs SOURCES)
list(FILTER _clock_sources EXCLUDE REGEX "device_time_stub.cpp$")
a5_tmr_case(test_scalar_access_deps.cpp NO_OBJS
    SOURCES ${_clock_sources} ${A5_RUNTIME_DIR}/runtime_core.cpp
    LINK a5_ut_support
    COMPILE_OPTIONS -ffunction-sections -fdata-sections
    LINK_OPTIONS ${_clock_gc_link_option}
    TIMEOUT 20)

a5_tmr_case(test_scheduler_cycle_accounting.cpp NO_OBJS
    SOURCES ${_clock_sources}
        ${A5_RUNTIME_DIR}/shared/runtime.cpp
        ${A5_RUNTIME_DIR}/scheduler/scheduler_dispatch.cpp
        ${A5_RUNTIME_DIR}/scheduler/scheduler_completion.cpp
        ${A5_RUNTIME_DIR}/scheduler/scheduler_cold_path.cpp
        ${SIMPLER_SRC}/common/tensormap_and_ringbuffer/aicpu/scheduler_failure.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/device_phase_aicpu.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/aicpu_device_config.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/sim/aicpu/platform_aicpu_affinity.cpp
        ${SIMPLER_SRC}/a5/platform/shared/aicpu/platform_regs.cpp
        ${SIMPLER_SRC}/a5/platform/shared/aicpu/pmu_collector_aicpu.cpp
    DEFINES SIMPLER_DFX=1 SIMPLER_SCHED_PROFILING=0
    LINK a5_ut_support
    COMPILE_OPTIONS -ffunction-sections -fdata-sections
    LINK_OPTIONS ${_clock_gc_link_option}
    TIMEOUT 20)

# Everything not named above is a plain case: one file, this runtime's whole
# object library, nothing else to say. Dropping a new test_*.cpp into this
# directory is all it takes — declaring one by hand above is what removes it
# from this sweep, so there is no separate list to keep in step.
simpler_ut_glob_cases(a5_tmr_case)
