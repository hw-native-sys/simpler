# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
#
# Object libraries and helpers for every host_build_graph target.

# host_build_graph object libraries, the hbg counterpart of a2a3_tmr_objs and
# a5_tmr_objs above. Two per arch, because the hbg tests split along one line:
# whether they drive the real orchestrator. <arch>_hbg_objs carries what every
# hbg target links; <arch>_hbg_orch_objs adds the orchestrator and the stubs
# standing in for what it calls. A target needing the real dep-gen and
# host-phase TUs links the plain one and lists those itself, since
# hbg_orch_stubs.cpp defines the same symbols.
foreach(arch a2a3 a5)
    simpler_ut_includes(${arch} host_build_graph aicpu _hbg_includes)

    # Scope statistics and device result state are shared by both executors.
    add_library(${arch}_hbg_objs OBJECT
        ${SIMPLER_SRC}/common/platform/shared/aicpu/scope_stats_collector_aicpu.cpp
        ${SIMPLER_SRC}/common/platform/shared/aicpu/device_run_result_base_aicpu.cpp
    )
    target_include_directories(${arch}_hbg_objs PUBLIC ${_hbg_includes})
    target_link_libraries(${arch}_hbg_objs PUBLIC ${arch}_ut_support)
    if(arch STREQUAL "a2a3")
        # Pull phase recording in only when a case does not provide its own collector.
        add_library(a2a3_hbg_phase_collector STATIC
            ${SIMPLER_SRC}/common/platform/shared/aicpu/chip_swimlane_collector_aicpu.cpp)
        target_include_directories(a2a3_hbg_phase_collector PRIVATE ${_hbg_includes})
        target_link_libraries(a2a3_hbg_phase_collector PUBLIC a2a3_ut_support)
        target_link_libraries(${arch}_hbg_objs PUBLIC a2a3_hbg_phase_collector)
        add_library(a2a3_hbg_full_arena STATIC ${SIMPLER_SRC}/common/host_build_graph/full_arena/runtime_init.cpp)
        target_include_directories(a2a3_hbg_full_arena PRIVATE ${_hbg_includes})
        target_link_libraries(${arch}_hbg_objs PUBLIC a2a3_hbg_full_arena)
    endif()

    add_library(${arch}_hbg_orch_objs OBJECT
        ${HBG_ORCH_SHARED_SOURCES}
        ${SIMPLER_SRC}/common/platform/shared/aicpu/args_dump_aicpu.cpp
    )
    target_include_directories(${arch}_hbg_orch_objs PUBLIC ${_hbg_includes})
endforeach()

# Tests for src/common/host_build_graph/ — the parts of that runtime shared
# between the architectures. Each case is declared once and built for every
# arch that covers it; a case naming one arch is covered under that arch only.

# Every case here covers src/common/host_build_graph, so the runtime is fixed.
macro(hbg_case)
    simpler_ut_runtime_case(hbg ${ARGV})
endmacro()

macro(hbg_cases)
    simpler_ut_cases(hbg_case ${ARGV})
endmacro()

hbg_case(test_hbg_scope_mode.cpp)
hbg_case(test_hbg_graph_async_submit.cpp
    DEFINES SIMPLER_HBG_RECORDER_TEST_HOOKS=1
    TIMEOUT 30)

# Fault injection uses ELF linker wrappers.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    hbg_case(test_hbg_heap_cache_allocation.cpp ORCH LINK_OPTIONS -Wl,--wrap=_Znwm)
    hbg_case(test_hbg_host_phase_failure.cpp
        SOURCES
            ${HBG_HOST_DIR}/host_phase_trace.cpp
            ${SIMPLER_SRC}/common/platform/shared/host/host_phase_records.cpp
            ${SIMPLER_SRC}/common/log/host_log.cpp
        LINK_OPTIONS -Wl,--wrap=pthread_key_create -Wl,--wrap=pthread_setspecific
        TIMEOUT 30)
else()
    simpler_ut_exclude_case(test_hbg_heap_cache_allocation.cpp)
    simpler_ut_exclude_case(test_hbg_host_phase_failure.cpp)
endif()

hbg_case(test_hbg_recorder_lifetime.cpp
    SOURCES ${SIMPLER_SRC}/common/worker/runtime_module.cpp
    INCLUDES ${SIMPLER_SRC}/common/worker
    LINK ${CMAKE_DL_LIBS})
foreach(arch a2a3 a5)
    simpler_ut_includes(${arch} host_build_graph host recorder_includes)
    add_library(${arch}_hbg_recorder_fixture SHARED
        ${CMAKE_SOURCE_DIR}/common/support/hbg_recorder_fixture.cpp
        ${HBG_HOST_DIR}/graph_recording.cpp
        ${HBG_HOST_DIR}/heap_planner.cpp
        ${HBG_HOST_DIR}/graph_recorder_pool.cpp
        ${HBG_HOST_DIR}/tensormap.cpp
        ${CMAKE_SOURCE_DIR}/support/unified_log_stubs.cpp
        ${CMAKE_SOURCE_DIR}/support/assert_stubs.cpp)
    target_include_directories(${arch}_hbg_recorder_fixture PRIVATE ${recorder_includes})
    target_compile_options(${arch}_hbg_recorder_fixture PRIVATE $<$<CXX_COMPILER_ID:GNU>:-fno-gnu-unique>)
    target_link_libraries(${arch}_hbg_recorder_fixture PRIVATE pthread)
    target_compile_definitions(${arch}_hbg_recorder_fixture PRIVATE SIMPLER_HBG_RECORDER_TEST_HOOKS=1)
    add_library(${arch}_hbg_recorder_acquire_only SHARED
        ${CMAKE_SOURCE_DIR}/common/support/hbg_recorder_fixture_acquire_only.cpp)
    add_library(${arch}_hbg_recorder_failed_acquire SHARED
        ${CMAKE_SOURCE_DIR}/common/support/hbg_recorder_fixture_failed_acquire.cpp)
    target_compile_definitions(test_${arch}_hbg_recorder_lifetime PRIVATE
        HBG_RECORDER_FIXTURE_PATH="$<TARGET_FILE:${arch}_hbg_recorder_fixture>"
        HBG_RECORDER_ACQUIRE_ONLY_FIXTURE_PATH="$<TARGET_FILE:${arch}_hbg_recorder_acquire_only>"
        HBG_RECORDER_FAILED_ACQUIRE_FIXTURE_PATH="$<TARGET_FILE:${arch}_hbg_recorder_failed_acquire>")
    add_dependencies(test_${arch}_hbg_recorder_lifetime
        ${arch}_hbg_recorder_fixture
        ${arch}_hbg_recorder_acquire_only
        ${arch}_hbg_recorder_failed_acquire)
    set_tests_properties(test_${arch}_hbg_recorder_lifetime PROPERTIES TIMEOUT 30)
endforeach()

hbg_case(test_capture_prepare_lifetime.cpp LINK ${CMAKE_DL_LIBS})
foreach(arch a2a3 a5)
    simpler_ut_includes(${arch} host_build_graph host context_includes)
    add_library(${arch}_context_fixture SHARED
        ${CMAKE_SOURCE_DIR}/common/support/capture_prepare_fixture.cpp
        ${HBG_HOST_DIR}/dep_gen_host_graph.cpp
        ${CMAKE_SOURCE_DIR}/support/unified_log_stubs.cpp
        ${CMAKE_SOURCE_DIR}/support/assert_stubs.cpp)
    target_include_directories(${arch}_context_fixture PRIVATE ${context_includes})
    target_compile_options(${arch}_context_fixture PRIVATE $<$<CXX_COMPILER_ID:GNU>:-fno-gnu-unique>)
    target_link_libraries(${arch}_context_fixture PRIVATE pthread)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_link_options(${arch}_context_fixture PRIVATE
            -Wl,--wrap=pthread_key_create -Wl,--wrap=pthread_key_delete -Wl,--wrap=pthread_setspecific)
    endif()
    target_compile_definitions(test_${arch}_hbg_capture_prepare_lifetime PRIVATE
        CONTEXT_FIXTURE_PATH="$<TARGET_FILE:${arch}_context_fixture>")
    add_dependencies(test_${arch}_hbg_capture_prepare_lifetime ${arch}_context_fixture)
    set_tests_properties(test_${arch}_hbg_capture_prepare_lifetime PROPERTIES TIMEOUT 20)
endforeach()


# These drive the real orchestrator, so they link the orchestrator object
# library. That is the whole of what they have beyond a plain case.
hbg_cases(
    test_hbg_graph_submit_failure.cpp
    test_hbg_heap_planner.cpp
    test_hbg_graph_image_arena.cpp
    test_hbg_graph_ed_qualification.cpp
    test_hbg_graph_recording_bounds.cpp
    # Calls the real calculate_output_layout, which comes with the orchestrator
    # library (globs host/).
    test_hbg_output_layout.cpp
    # Repeated real binds over retained scratch: reinit, a failed discharge, and
    # the same calculate_output_layout reachable through the orchestrator library.
    test_hbg_scratch_retention.cpp
    ORCH)

hbg_case(test_hbg_graph_cache.cpp
    SOURCES ${SIMPLER_SRC}/common/host_build_graph/device/graph_execution.cpp)

# TaskId is arch-agnostic (src/common/host_build_graph/task_id.h) and
# header-only, so one arch's include path exercises the whole handle.
hbg_case(test_hbg_task_id.cpp ARCHS a2a3 SCOPE common)

# Drives the real hbg bind/validate against a fake HostApi. bind takes the
# resolved host-orch entry points as a parameter, so this needs no orchestration
# .so — the test supplies its own two function pointers.
#
# Lists the orchestrator and shared runtime members directly rather than linking
# the orch library: that library carries hbg_orch_stubs.cpp, whose dep-gen and
# host-phase stubs collide with the real TUs this test needs for
# dep_gen_host_graph_begin_capture and the bind-phase records.
hbg_case(test_hbg_bind_ledger.cpp
    SOURCES
        ${SIMPLER_SRC}/@arch@/runtime/host_build_graph/host/runtime_maker.cpp
        ${HBG_HOST_DIR}/orchestrator.cpp
        ${HBG_HOST_DIR}/graph_recording.cpp
        ${HBG_HOST_DIR}/heap_planner.cpp
        ${HBG_HOST_DIR}/graph_submit.cpp
        ${HBG_HOST_DIR}/graph_host_state.cpp
        ${HBG_HOST_DIR}/orch_profiling.cpp
        ${HBG_SHARED_RUNTIME_SOURCES}
        ${HBG_HOST_DIR}/runtime_core.cpp
        ${HBG_HOST_DIR}/dep_gen_host_graph.cpp
        ${HBG_HOST_DIR}/graph_recorder_pool.cpp
        ${HBG_HOST_DIR}/host_phase_trace.cpp
        ${SIMPLER_SRC}/common/platform/shared/host/host_phase_records.cpp
        ${HBG_HOST_DIR}/ready_queue_sizing.cpp
        ${HBG_HOST_DIR}/host_tensor_access.cpp
        ${SIMPLER_SRC}/common/platform/shared/host/platform_compile_info.cpp
        ${SIMPLER_SRC}/common/platform/shared/aicpu/args_dump_aicpu.cpp
        # support/unified_log_stubs.cpp already defines unified_log_*; only
        # HostLogger is missing, so this takes host_log.cpp for that alone.
        ${SIMPLER_SRC}/common/log/host_log.cpp)

if(TARGET test_a5_hbg_bind_ledger)
    target_include_directories(test_a5_hbg_bind_ledger PRIVATE ${A5_HBG_DIR})
    target_link_libraries(test_a5_hbg_bind_ledger PRIVATE ${CMAKE_DL_LIBS})
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_link_options(test_a5_hbg_bind_ledger PRIVATE -Wl,--wrap=pthread_mutex_unlock)
    endif()
    target_sources(test_a5_hbg_bind_ledger PRIVATE
        ${A5_HBG_CALENDAR_SOURCES}
        ${A5_HBG_DIR}/host/profiling.cpp)
endif()

# Which maker states the caller device buffers a run produces. a2a3's does; a5's makes no such
# statement, so the cases covering the declaration assert the opposite fact there rather than
# skipping. Named after the property, not the arch, so the assertions read as what they check.
if(TARGET test_a2a3_hbg_bind_ledger)
    target_compile_definitions(test_a2a3_hbg_bind_ledger
        PRIVATE SIMPLER_TEST_HBG_MAKER_DECLARES_CALLER_WRITES=1)
endif()

hbg_case(test_hbg_heap_probe.cpp
    SOURCES
        ${SIMPLER_SRC}/@arch@/runtime/host_build_graph/host/runtime_maker.cpp
        ${HBG_HOST_DIR}/orchestrator.cpp
        ${HBG_HOST_DIR}/graph_recording.cpp
        ${HBG_HOST_DIR}/heap_planner.cpp
        ${HBG_HOST_DIR}/graph_submit.cpp
        ${HBG_HOST_DIR}/graph_host_state.cpp
        ${HBG_HOST_DIR}/orch_profiling.cpp
        ${HBG_SHARED_RUNTIME_SOURCES}
        ${HBG_HOST_DIR}/runtime_core.cpp
        ${HBG_HOST_DIR}/dep_gen_host_graph.cpp
        ${HBG_HOST_DIR}/graph_recorder_pool.cpp
        ${HBG_HOST_DIR}/host_phase_trace.cpp
        ${SIMPLER_SRC}/common/platform/shared/host/host_phase_records.cpp
        ${HBG_HOST_DIR}/ready_queue_sizing.cpp
        ${HBG_HOST_DIR}/host_tensor_access.cpp
        ${SIMPLER_SRC}/common/platform/shared/host/platform_compile_info.cpp
        ${SIMPLER_SRC}/common/platform/shared/aicpu/args_dump_aicpu.cpp
        ${SIMPLER_SRC}/common/log/host_log.cpp)

if(TARGET test_a5_hbg_heap_probe)
    target_include_directories(test_a5_hbg_heap_probe PRIVATE ${A5_HBG_DIR})
    target_link_libraries(test_a5_hbg_heap_probe PRIVATE ${CMAKE_DL_LIBS})
    target_sources(test_a5_hbg_heap_probe PRIVATE
        ${A5_HBG_CALENDAR_SOURCES}
        ${A5_HBG_DIR}/host/profiling.cpp)
endif()

# A2A3 uses AICPU dispatch and its drain/stall protocol.
hbg_case(test_hbg_scheduler_drain.cpp ARCHS a2a3
    SOURCES
        ${SIMPLER_SRC}/@arch@/runtime/host_build_graph/runtime/scheduler/scheduler_completion.cpp
        ${SIMPLER_SRC}/@arch@/platform/shared/aicpu/pmu_collector_aicpu.cpp
        ${SIMPLER_SRC}/common/platform/shared/aicpu/args_dump_aicpu.cpp
        ${SIMPLER_SRC}/common/platform/shared/aicpu/device_phase_aicpu.cpp
        ${SIMPLER_SRC}/a2a3/platform/sim/aicpu/inner_platform_regs.cpp)

hbg_case(test_hbg_stall_dump_level.cpp ARCHS a2a3
    SOURCES
        ${SIMPLER_SRC}/@arch@/runtime/host_build_graph/runtime/scheduler/scheduler_cold_path.cpp
        ${SIMPLER_SRC}/@arch@/runtime/host_build_graph/runtime/scheduler/scheduler_completion.cpp
        ${SIMPLER_SRC}/@arch@/platform/shared/aicpu/pmu_collector_aicpu.cpp
        # Defines get_dev_l2_cache_offset(), which the cold path reads to seed
        # every core's GlobalContext.
        ${SIMPLER_SRC}/common/platform/shared/aicpu/aicpu_device_config.cpp
        ${SIMPLER_SRC}/common/platform/shared/aicpu/args_dump_aicpu.cpp
        ${SIMPLER_SRC}/common/platform/shared/aicpu/device_phase_aicpu.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/support/stall_dump_level_a2a3_stubs.cpp
        ${SIMPLER_SRC}/a2a3/platform/sim/aicpu/inner_platform_regs.cpp)

# The accumulator is header-only and arch-agnostic, and the test reaches it by
# the host_build_graph/ prefix rather than by bare name, so src/common alone
# puts it on the path — no runtime contract, hence not an hbg_case.
simpler_ut_add_target(NAME test_async_poll_phase_accumulator
    SOURCES test_async_poll_phase_accumulator.cpp
    INCLUDES ${SIMPLER_SRC}/common
    LABEL no_hardware)

# NativeRunContext::publish_acceptance is the only path that marks a task
# accepted, and it is keyed on the launch receipt's identity.
hbg_case(test_native_run_acceptance.cpp
    SOURCES  ${HBG_COMMON_SHARED_DIR}/runtime.cpp
    INCLUDES ${SIMPLER_SRC}/common/worker)

# Explicit host views never acquire device mappings or invoke device copies.
hbg_case(test_hbg_tensor_access.cpp
    SOURCES ${HBG_HOST_DIR}/host_tensor_access.cpp)

hbg_case(test_hbg_slot_claim.cpp ORCH
    SOURCES ${SIMPLER_SRC}/common/host_build_graph/device/graph_execution.cpp)

# These protocols belong to the active A2A3 AICPU executor.
hbg_cases(
    test_hbg_async_wait_init.cpp
    test_hbg_ed_qualification.cpp
    test_hbg_ready_queue_seed.cpp
    test_hbg_mailbox_init.cpp
    ARCHS a2a3 ORCH)

hbg_cases(
    test_hbg_aicpu_graph_activation.cpp
    test_hbg_aicpu_graph_wake.cpp
    test_hbg_aicpu_graph_scheduling.cpp
    ARCHS a2a3 ORCH
    SOURCES ${SIMPLER_SRC}/common/host_build_graph/device/graph_execution.cpp)

# WSE shares the mandatory GraphSubmitOptions orchestration surface with A5.
simpler_ut_includes(wse host_build_graph host _wse_hbg_orch_includes)
simpler_ut_add_target(NAME test_wse_hbg_graph_submit_contract
    ARCH wse RUNTIME host_build_graph TIER host
    SOURCES
        ${CMAKE_SOURCE_DIR}/a5/runtime/host_build_graph/test_hbg_graph_submit_contract.cpp
        ${SIMPLER_SRC}/common/host_build_graph/host/orchestration/orch_binding.cpp
        ${CMAKE_SOURCE_DIR}/support/assert_stubs.cpp
    INCLUDES ${_wse_hbg_orch_includes}
    SCOPE wse LABEL no_hardware)

# WSE consumes the same recorded Graph flags through its Host parser.
simpler_ut_add_target(NAME test_wse_hbg_graph_image_flags
    ARCH wse RUNTIME host_build_graph TIER host
    SOURCES test_wse_graph_image_flags.cpp
        ${SIMPLER_SRC}/wse/runtime/host_build_graph/host/native_graph_plan.cpp
    INCLUDES ${SIMPLER_SRC}/wse/runtime/host_build_graph/host
        ${HBG_HOST_DIR}
        ${SIMPLER_SRC}/common/host_build_graph
        ${CMAKE_SOURCE_DIR}
    SCOPE common LABEL no_hardware)

# Process-shared WSE rendezvous lifetime and failure handling.
simpler_ut_add_target(NAME test_wse_group_service
    ARCH wse RUNTIME host_build_graph TIER host
    SOURCES test_wse_group_service.cpp
        ${SIMPLER_SRC}/wse/platform/sim/host/group_service.cpp
    INCLUDES ${SIMPLER_SRC}/wse/platform/sim/host ${SIMPLER_SRC}/common/worker
    SCOPE wse LABEL no_hardware TIMEOUT 40)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(test_wse_group_service PRIVATE
        -Wl,--wrap=pthread_cond_timedwait -Wl,--wrap=pthread_mutex_lock)
endif()

hbg_case(test_hbg_urma_shutdown.cpp ARCHS a5 ORCH
    INCLUDES ${SIMPLER_SRC}/a5/runtime/host_build_graph)

# Everything else here is a case of this runtime with nothing beyond the
# directory's own contract, built for both arches. Declaring one above takes it
# out of this sweep, so the exceptions are the declarations themselves.
simpler_ut_glob_cases(hbg_case)

# Fault injection checks selector publication without leaving a borrowed pointer.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    foreach(arch IN ITEMS a2a3 a5)
        target_link_options(test_${arch}_hbg_graph_recording_bounds PRIVATE -Wl,--wrap=pthread_setspecific)
    endforeach()
endif()
