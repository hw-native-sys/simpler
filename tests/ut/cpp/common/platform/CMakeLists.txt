# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
#
# Tests for src/common/platform/ and the per-arch platform trees it mirrors.
#
# Platform sources have no build of their own — they compile into each runtime's
# image, against one arch's headers — so how many times a case here is built is
# a property of what it reaches, and every declaration says which axis it
# repeats along. SINGLE is the claim that the case opens nothing under
# src/<arch>/platform or src/<arch>/runtime, so one build is every build; it is
# checked by preprocessing the case and reading the files the preprocessor
# opened, not assumed from how the case was declared before.

# The directory's own shape: src/common/worker on top of the common contract,
# since the host-side platform headers reach the worker types by bare name, and
# the arch's support archive, which supplies whatever CANN platform symbol a
# case leaves undefined. A case compiling a real one of those instead never
# pulls the archive's copy, so it says nothing about it.
macro(platform_case src)
    simpler_ut_platform_case(${src}
        INCLUDES ${SIMPLER_SRC}/common/worker
        LINK @arch@_ut_support
        ${ARGN})
endmacro()

macro(platform_single_case src)
    platform_case(${src} SINGLE ${ARGN})
endmacro()

macro(platform_cases)
    simpler_ut_cases(platform_case ${ARGV})
endmacro()

# The device linker combines the cube and vector compilations into one mixed image.
platform_case(test_incore_state.cpp PER_ARCH
    SOURCES ${SIMPLER_COMMON_PLATFORM_DIR}/onboard/aicore/incore_state.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/support/incore_state/vector.cpp
    INCLUDES ${SIMPLER_COMMON_PLATFORM_DIR} ${SIMPLER_SRC}/@arch@/platform/onboard/aicore
    INCLUDES_BEFORE ${CMAKE_CURRENT_SOURCE_DIR}/support/incore_state
    DEFINES __CCE_AICORE__=1)

# Hand a PMU case the arch discriminator it needs, for every runtime the case
# was built against. a5 declares write_reg out-of-line with a 64-bit value
# where a2a3 has it inline, and the headers carry no arch macro to tell them
# apart — the counter counts are constexpr, not #defines — so the build says it.
macro(simpler_pmu_arch_a5_define stem)
    foreach(_rt_tag hbg tmr)
        if(TARGET test_a5_${_rt_tag}_${stem})
            target_compile_definitions(test_a5_${_rt_tag}_${stem} PRIVATE SIMPLER_TEST_PMU_ARCH_A5=1)
        endif()
    endforeach()
endmacro()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
platform_case(test_aicore_tls_keys.cpp PER_ARCH PER_RUNTIME
    SOURCES ${SIMPLER_SRC}/@arch@/platform/sim/aicore/kernel.cpp
    INCLUDES ${SIMPLER_SRC}/@arch@/platform/sim/aicore
        ${SIMPLER_SRC}/@arch@/runtime/@runtime@/runtime
        ${SIMPLER_SRC}/@arch@/runtime/@runtime@/common)

foreach(arch a2a3 a5)
    if(arch STREQUAL "a2a3")
        set(key_count 5)
    else()
        set(key_count 9)
    endif()
    foreach(runtime ${SIMPLER_RUNTIMES})
        simpler_runtime_tag("${runtime}" tag)
        set(fixture aicore_tls_${arch}_${tag})
        simpler_ut_includes(${arch} ${runtime} host fixture_includes)
        add_library(${fixture} SHARED
            ${SIMPLER_SRC}/${arch}/platform/sim/aicore/kernel.cpp
            ${CMAKE_SOURCE_DIR}/common/support/aicore_tls_executor_stub.cpp)
        target_include_directories(${fixture} PRIVATE ${fixture_includes}
            ${SIMPLER_SRC}/${arch}/platform/sim/aicore)
        target_compile_options(${fixture} PRIVATE $<$<CXX_COMPILER_ID:GNU>:-fno-gnu-unique>)
        target_link_libraries(${fixture} PRIVATE pthread)
        set(test_target test_${arch}_${tag}_aicore_tls_keys)
        target_compile_definitions(${test_target} PRIVATE
            TEST_TLS_MODULE_PATH="$<TARGET_FILE:${fixture}>" TEST_TLS_KEY_COUNT=${key_count})
        target_link_libraries(${test_target} PRIVATE ${CMAKE_DL_LIBS})
        target_link_options(${test_target} PRIVATE -Wl,--wrap=pthread_setspecific)
        add_dependencies(${test_target} ${fixture})
        set_tests_properties(${test_target} PROPERTIES TIMEOUT 30)
    endforeach()
endforeach()

else()
    simpler_ut_exclude_case(test_aicore_tls_keys.cpp)
endif()

# ---------------------------------------------------------------------------
# Cases carrying production sources of their own
# ---------------------------------------------------------------------------

# Kernel-mode phase machine and restricted-vocabulary tables, table-driven with
# fake ops: init/close balance, poison, sticky CLOSING with retry, and the
# separate runtime-error vs teardown-error slots.
platform_case(test_kernel_execution_state.cpp PER_ARCH
    SOURCES ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/kernel_execution_state.cpp)

platform_single_case(test_lane_mask.cpp)
platform_single_case(test_lane_demand_counter.cpp)

if(APPLE)
    set(_mix_lane_gc -Wl,-dead_strip)
else()
    set(_mix_lane_gc -Wl,--gc-sections)
endif()
simpler_ut_add_target(NAME test_a2a3_hbg_mix_lane_priority ARCH a2a3 RUNTIME host_build_graph TIER aicpu
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/test_mix_lane_priority.cpp
        ${SIMPLER_SRC}/common/host_build_graph/device/graph_execution.cpp
        ${SIMPLER_SRC}/a2a3/runtime/host_build_graph/runtime/scheduler/scheduler_dispatch.cpp
        ${SIMPLER_SRC}/a2a3/runtime/host_build_graph/runtime/scheduler/scheduler_completion.cpp
        ${SIMPLER_SRC}/common/platform/shared/aicpu/device_phase_aicpu.cpp
    DEFINES SIMPLER_DFX=0 LINK a2a3_ut_support
    COMPILE_OPTIONS -ffunction-sections -fdata-sections LINK_OPTIONS ${_mix_lane_gc} TIMEOUT 30)

simpler_ut_add_target(NAME test_a2a3_tmr_mix_lane_priority ARCH a2a3 RUNTIME tensormap_and_ringbuffer TIER aicpu
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/test_mix_lane_priority.cpp
        ${SIMPLER_SRC}/common/tensormap_and_ringbuffer/aicpu/scheduler_failure.cpp
        ${SIMPLER_SRC}/a2a3/runtime/tensormap_and_ringbuffer/runtime/scheduler/scheduler_dispatch.cpp
        ${SIMPLER_SRC}/a2a3/runtime/tensormap_and_ringbuffer/runtime/scheduler/scheduler_completion.cpp
        ${SIMPLER_SRC}/common/platform/shared/aicpu/device_phase_aicpu.cpp
        ${SIMPLER_SRC}/a2a3/platform/sim/aicpu/inner_platform_regs.cpp
    DEFINES SIMPLER_DFX=0 LINK a2a3_ut_support
    COMPILE_OPTIONS -ffunction-sections -fdata-sections LINK_OPTIONS ${_mix_lane_gc} TIMEOUT 30)



# ChipReadyQueue profiling belongs to the A2A3 AICPU scheduler.
simpler_ut_add_target(NAME test_a2a3_hbg_mix_lane_profiling ARCH a2a3 RUNTIME host_build_graph TIER aicpu
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/test_mix_lane_queue_profiling.cpp
    DEFINES SIMPLER_DFX=1 SIMPLER_ORCH_PROFILING=1 SIMPLER_SCHED_PROFILING=1 LINK a2a3_ut_support TIMEOUT 30)
simpler_ut_add_target(NAME test_a2a3_tmr_mix_lane_profiling ARCH a2a3 RUNTIME tensormap_and_ringbuffer TIER aicpu
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/test_mix_lane_queue_profiling.cpp
    DEFINES SIMPLER_DFX=1 SIMPLER_ORCH_PROFILING=1 SIMPLER_SCHED_PROFILING=1 LINK a2a3_ut_support TIMEOUT 30)
platform_single_case(test_comm_workspaces.cpp)
platform_single_case(test_comm_sim_domain_cleanup.cpp)

# The growth coordinator is production: the onboard host runtime links this
# same translation unit, so the trim, the retry policy and the holder discovery
# under test are the ones the device runner calls rather than a copy of them.
platform_case(test_run_resource_trim.cpp PER_ARCH
    SOURCES ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/run_resource_growth.cpp)

platform_single_case(test_callable_diagnostics.cpp
    SOURCES ${HOST_LOG_TEST_SOURCES}
    INCLUDES ${SIMPLER_LOG_DIR})

# Sim kernel threads publish one sticky completion state. A gated unit test
# proves submission and completion are separate without relying on kernel
# duration or host scheduling.
platform_case(test_sim_run_completion.cpp PER_ARCH
    INCLUDES ${SIMPLER_COMMON_PLATFORM_DIR}/sim/host)

# RegisterCallableArgs lives in the arch platform headers, and a2a3's
# kernel_args.h is not a5's, so the POD shape this checks is checked per arch.
platform_case(test_runtime_orch_so.cpp PER_ARCH)
platform_case(test_execution_gate.cpp PER_ARCH)

# Both compile the host logger alongside themselves, so they take the platform
# stubs without the log group — the one entry unified_log_host.cpp replaces.
platform_cases(
    test_buffer_pool_manager.cpp
    test_profiler_base.cpp
    PER_ARCH
    SOURCES ${HOST_LOG_TEST_SOURCES}
    INCLUDES ${SIMPLER_LOG_DIR})

# MemoryAllocator byte-counter test: links the SIM impl (std::malloc/free,
# no CANN) the same way test_buffer_pool_manager pulls unified_log.
platform_single_case(test_memory_allocator.cpp
    SOURCES ${SIMPLER_COMMON_PLATFORM_DIR}/sim/host/memory_allocator.cpp ${HOST_LOG_TEST_SOURCES}
    INCLUDES ${SIMPLER_LOG_DIR})

# ReportedPool lifecycle: host-only, with the sim allocator as its byte source.
platform_case(test_reported_pool.cpp PER_ARCH
    SOURCES ${SIMPLER_COMMON_PLATFORM_DIR}/sim/host/memory_allocator.cpp ${HOST_LOG_TEST_SOURCES}
    INCLUDES ${SIMPLER_LOG_DIR})

# Each of these covers a header-only piece of the arch's platform surface and
# needs nothing compiled in but the CANN platform stand-in.
platform_cases(
    test_profiler_device_engine.cpp
    test_worker_chip_orch_endpoint.cpp
    test_region_instance_view.cpp
    PER_ARCH)

# SPSQ region template is header-only under src/common/platform and opens no
# arch or runtime headers, so one build covers it.
platform_single_case(test_region_template.cpp)

platform_case(test_scope_stats_collector.cpp PER_ARCH
    SOURCES
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/scope_stats_collector.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/scope_stats_retained_runs.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/scope_stats_collector_aicpu.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/device_run_result_base_aicpu.cpp
        ${SIMPLER_SRC}/@arch@/platform/sim/host/profiling_copy.cpp
    TIER aicpu)

# Detached host shadows keep a failed held-buffer read distinct from a valid
# shared accounting read, including on the otherwise SVM architecture.
platform_case(test_scope_stats_read_failure.cpp PER_ARCH
    SOURCES
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/scope_stats_collector.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/scope_stats_retained_runs.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/scope_stats_collector_aicpu.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/device_run_result_base_aicpu.cpp
    TIER aicpu)

platform_case(test_scope_stats_retained_runs.cpp PER_ARCH
    SOURCES
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/scope_stats_collector.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/scope_stats_retained_runs.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/scope_stats_collector_aicpu.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/device_run_result_base_aicpu.cpp
        ${SIMPLER_SRC}/@arch@/platform/sim/host/profiling_copy.cpp
    TIER aicpu)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    foreach(arch a2a3 a5)
        target_link_options(test_${arch}_scope_stats_retained_runs PRIVATE "-Wl,--wrap=pthread_mutex_lock")
    endforeach()
endif()

# Who owns a host-built dependency graph between its thread and its file. Not
# per-arch or per-runtime: the exporter names no runtime symbol — the hand-off
# arrives as a function pointer — and holds nothing a device writes.
platform_single_case(test_host_graph_exporter.cpp
    SOURCES
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/host_graph_exporter.cpp)

# AICPU-side dep_gen writer. Both axes: the record it writes carries the
# runtime's TaskId, so the case resolves its bare "task_id.h" to the runtime it
# was built for.
platform_case(test_dep_gen_collector_aicpu.cpp PER_ARCH PER_RUNTIME
    SOURCES
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/dep_gen_collector_aicpu.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/device_run_result_base_aicpu.cpp)

# dep_gen run identity + buffer ownership, device producer and host collector in
# one binary so the whole chain (acquire -> record -> flush -> host copy ->
# return) is production code. The runtime axis supplies SIMPLER_RUNTIME_NAME
# along with the handle layout, so the case names neither for itself.
platform_case(test_dep_gen_run_identity.cpp PER_ARCH PER_RUNTIME
    SOURCES
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/dep_gen_collector.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/dep_gen_retained_runs.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/dep_gen_collector_aicpu.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/device_run_result_base_aicpu.cpp
        ${SIMPLER_SRC}/@arch@/platform/sim/host/profiling_copy.cpp
    TIER aicpu)

# One run's terminal record: the wire layout every arch/runtime pair publishes,
# the AICPU publisher, and the fold that picks the code. The sim cache_ops give
# the publisher's flushes a host-side no-op implementation.
platform_single_case(test_run_terminal_record.cpp
    SOURCES ${SIMPLER_COMMON_PLATFORM_DIR}/sim/aicpu/cache_ops.cpp)

# Per-callable_id orch SO file naming regression (see rtStreamSynchronize
# 507018 root cause). Compiles the onboard `create_orch_so_file` against the
# test source so it runs on no-hw runners too.
platform_single_case(test_orch_so_file.cpp
    SOURCES ${SIMPLER_COMMON_PLATFORM_DIR}/onboard/aicpu/orch_so_file.cpp)

# Onboard uses CANN for DEBUG/INFO/WARN/ERROR but keeps TIMING on simpler's
# finer threshold. The dlog stub makes the CANN levels available without SDK
# headers or hardware.
platform_single_case(test_onboard_device_log_level.cpp
    SOURCES ${SIMPLER_COMMON_PLATFORM_DIR}/onboard/aicpu/device_log.cpp
    INCLUDES ${CMAKE_SOURCE_DIR}/support)

# ---------------------------------------------------------------------------
# Cases whose shape the factory cannot express
# ---------------------------------------------------------------------------

# Not a case: a static_assert compiled once per {arch, variant}, asserting that
# spin_hint.h aliases PLATFORM_TENSOR_DATA_WAIT_TIMEOUT_MS to the default from
# its own variant's platform_config.h. The assertion is the build — an alias
# pointing at the other variant's default fails to compile, and there is
# nothing to run or register. The variant axis is this check's alone; no case
# in the tree varies along it.
foreach(arch a2a3 a5)
    foreach(variant onboard sim)
        string(TOUPPER ${variant} variant_uc)
        add_library(${arch}_${variant}_spin_selector_check OBJECT
            ${CMAKE_CURRENT_SOURCE_DIR}/spin_hint_selector_check.cpp
        )
        target_compile_definitions(${arch}_${variant}_spin_selector_check PRIVATE
            EXPECTED_TENSOR_DATA_WAIT_TIMEOUT_MS=PLATFORM_${variant_uc}_TENSOR_DATA_WAIT_TIMEOUT_MS
        )
        target_include_directories(${arch}_${variant}_spin_selector_check PRIVATE
            ${SIMPLER_SRC}/${arch}/platform/include
            ${SIMPLER_COMMON_PLATFORM_DIR}/${variant}/aicpu
            ${SIMPLER_COMMON_PLATFORM_DIR}/include
        )
    endforeach()
endforeach()

# Two loadable stand-ins for a host runtime, built from one source under two
# names so the test can hold two distinct RTLD_LOCAL images at once. Each
# compiles the production binding translation unit.
foreach(client_suffix a b)
    add_library(test_device_fault_client_${client_suffix} SHARED
        ${CMAKE_SOURCE_DIR}/common/support/device_fault_client.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/device_fault_monitor_binding.cpp
    )
    target_include_directories(test_device_fault_client_${client_suffix} PRIVATE
        ${SIMPLER_COMMON_PLATFORM_DIR}/include
        ${SIMPLER_SRC}/common
    )
    target_link_libraries(test_device_fault_client_${client_suffix} PRIVATE pthread)
endforeach()

platform_single_case(test_device_fault_cross_dso.cpp
    DEFINES
        TEST_DEVICE_FAULT_CLIENT_A_PATH="$<TARGET_FILE:test_device_fault_client_a>"
        TEST_DEVICE_FAULT_CLIENT_B_PATH="$<TARGET_FILE:test_device_fault_client_b>"
    LINK    ${CMAKE_DL_LIBS}
    DEPENDS test_device_fault_client_a test_device_fault_client_b)

# Context-lifetime AICore argument owner, and the publication helper beside it.
# Both pin where the uploaded prefix of a Runtime image stops: they assert it
# ends at offsetof(DeviceRuntimeLaunchDesc, teardown_gates), the device-
# initialized tail the host must not overwrite. Each arch reads that layout out
# of its own kernel_args.h, so the pair is built per arch.
#
set(KERNEL_ARGS_FIXTURES ${CMAKE_SOURCE_DIR}/support/kernel_args)
set(KERNEL_ARGS_INCLUDES ${SIMPLER_COMMON_PLATFORM_DIR}/onboard/host ${SIMPLER_SRC}/common/worker)



# Compile the actual onboard helper/allocator without an SDK. support/kernel_args
# stands in for the CANN headers and must precede the gtest prefix, which on a
# machine with CANN installed carries acl/acl.h and runtime/rt.h of its own.
set(ONBOARD_ALLOCATOR_SOURCES
    A2A3_SOURCES ${SIMPLER_SRC}/a2a3/platform/onboard/host/memory_allocator.cpp
    A5_SOURCES ${SIMPLER_COMMON_PLATFORM_DIR}/onboard/host/memory_allocator.cpp)
set(KERNEL_ARGS_HELPER_TEST_SOURCES
    ${SIMPLER_COMMON_PLATFORM_DIR}/onboard/host/device_runner_helpers.cpp)

tmr_case(test_kernel_args_helper.cpp
    ${ONBOARD_ALLOCATOR_SOURCES}
    SOURCES ${KERNEL_ARGS_HELPER_TEST_SOURCES}
            ${SIMPLER_SRC}/@arch@/runtime/tensormap_and_ringbuffer/runtime/shared/runtime.cpp
    INCLUDES_BEFORE ${CMAKE_SOURCE_DIR}/support/kernel_args ${KERNEL_ARGS_INCLUDES})

hbg_case(test_kernel_args_helper.cpp
    ${ONBOARD_ALLOCATOR_SOURCES}
    SOURCES ${KERNEL_ARGS_HELPER_TEST_SOURCES} ${HBG_COMMON_SHARED_DIR}/runtime.cpp
    INCLUDES_BEFORE ${CMAKE_SOURCE_DIR}/support/kernel_args ${KERNEL_ARGS_INCLUDES})

# The three device lengths of a Runtime descriptor, answered by whichever
# runtime and arch the executable was compiled for. What it covers is the
# runtime trees, not this directory's: the symbols come from a bare
# "runtime.h", which src/common/host_build_graph/ and
# src/<arch>/runtime/tensormap_and_ringbuffer/runtime/ each answer with their
# own. Those two sit at different levels of src, so the pair has no shared
# directory to mirror, and the case stays beside the platform helper that
# publishes the prefixes it measures.
tmr_case(test_runtime_workers_boundary.cpp
    SOURCES ${SIMPLER_SRC}/@arch@/runtime/tensormap_and_ringbuffer/runtime/shared/runtime.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/test_runtime_workers_boundary_tmr.cpp)

hbg_case(test_runtime_workers_boundary.cpp
    SOURCES ${HBG_COMMON_SHARED_DIR}/runtime.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/test_runtime_workers_boundary_hbg.cpp)

# The publication side, and a case of this directory's own: it drives the real
# onboard helper and allocator, and takes the CANN stand-in its siblings above
# do. The Runtime it publishes supplies the prefixes, nothing more.
tmr_case(test_runtime_workers_publication.cpp
    ${ONBOARD_ALLOCATOR_SOURCES}
    SOURCES ${KERNEL_ARGS_HELPER_TEST_SOURCES}
            ${SIMPLER_SRC}/@arch@/runtime/tensormap_and_ringbuffer/runtime/shared/runtime.cpp
    INCLUDES_BEFORE ${CMAKE_SOURCE_DIR}/support/kernel_args ${KERNEL_ARGS_INCLUDES})

hbg_case(test_runtime_workers_publication.cpp
    ${ONBOARD_ALLOCATOR_SOURCES}
    SOURCES ${KERNEL_ARGS_HELPER_TEST_SOURCES} ${HBG_COMMON_SHARED_DIR}/runtime.cpp
    INCLUDES_BEFORE ${CMAKE_SOURCE_DIR}/support/kernel_args ${KERNEL_ARGS_INCLUDES})

# Which route a run's entry values take, and that the route is chosen after
# prepare captured them. Same pairing as the publication case above, and for the
# same reason: one source, one build per runtime, each resolving "runtime.h" to
# its own. The trb build additionally covers the descriptor's wire offsets and
# the raw-byte decode in its explicit runtime-specific case source.
tmr_case(test_launch_entry_args.cpp
    ${ONBOARD_ALLOCATOR_SOURCES}
    SOURCES ${KERNEL_ARGS_HELPER_TEST_SOURCES}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_launch_entry_args_tmr.cpp
            ${SIMPLER_SRC}/@arch@/runtime/tensormap_and_ringbuffer/runtime/shared/runtime.cpp
    INCLUDES_BEFORE ${KERNEL_ARGS_FIXTURES} ${KERNEL_ARGS_INCLUDES})

hbg_case(test_launch_entry_args.cpp
    ${ONBOARD_ALLOCATOR_SOURCES}
    SOURCES ${KERNEL_ARGS_HELPER_TEST_SOURCES} ${HBG_COMMON_SHARED_DIR}/runtime.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/test_launch_entry_args_hbg.cpp
    INCLUDES_BEFORE ${KERNEL_ARGS_FIXTURES} ${KERNEL_ARGS_INCLUDES})

# A loadable stand-in for a compiled AICore child kernel. The sim
# registration writes each child's binary to a temp file, dlopens it and
# resolves kernel_entry, so a case wanting that path to succeed needs bytes
# that really are a shared object exporting that symbol. MODULE, because
# nothing links it — the case reads the file and hands the registration its
# contents.
add_library(test_fake_child_kernel MODULE
    ${CMAKE_CURRENT_SOURCE_DIR}/support/fake_child_kernel.cpp)
set_target_properties(test_fake_child_kernel PROPERTIES PREFIX "" POSITION_INDEPENDENT_CODE ON)

# Registration ownership and the per-run function-table reference, driven
# through the real sim runner pool: its upload, record, bind, unregister and
# release are production code here. Sim is the variant whose registration needs
# no SDK — its "upload" is a host scratch plus a real dlopen of each child — so
# this reaches src/common/platform/sim and the arch's own collectors, and takes
# the hbg Runtime because a bind installs the reference into that descriptor.
set(SIM_CALLABLE_POOL_SOURCES
    ${SIMPLER_COMMON_PLATFORM_DIR}/sim/host/device_runner_base.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/sim/host/memory_allocator.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/sim/sim_context/cpu_sim_context.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/args_dump_collector.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/args_dump_retained_runs.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/chip_swimlane_collector.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/scope_stats_collector.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/scope_stats_retained_runs.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/host_graph_exporter.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/host_phase_records.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/platform_compile_info.cpp
    ${SIMPLER_SRC}/@arch@/platform/shared/host/pmu_collector.cpp
    ${SIMPLER_SRC}/@arch@/platform/sim/host/profiling_copy.cpp
    ${SIMPLER_SRC}/common/platform_comm/comm_sim.cpp
    # support/unified_log_stubs.cpp already defines unified_log_*; only
    # HostLogger is missing, so this takes host_log.cpp for that alone.
    ${SIMPLER_SRC}/common/log/host_log.cpp)
set(SIM_CALLABLE_POOL_INCLUDES
    ${SIMPLER_COMMON_PLATFORM_DIR}/sim/host
    ${SIMPLER_COMMON_PLATFORM_DIR}/sim/sim_context
    ${SIMPLER_SRC}/common/log
    ${SIMPLER_SRC}/common/worker)

hbg_case(test_sim_callable_pool.cpp
    TIMEOUT 90
    SOURCES  ${SIM_CALLABLE_POOL_SOURCES} ${HBG_COMMON_SHARED_DIR}/runtime.cpp
    INCLUDES ${SIM_CALLABLE_POOL_INCLUDES}
    # chip_swimlane_collector.cpp refuses to compile without the runtime name,
    # and this case's runtime is fixed by the macro it is declared with.
    DEFINES
        SIMPLER_RUNTIME_NAME="host_build_graph"
        FAKE_KERNEL_SO_PATH="$<TARGET_FILE:test_fake_child_kernel>"
    LINK    ${CMAKE_DL_LIBS}
    DEPENDS test_fake_child_kernel)

# The same case against the other runtime: the registration-owned tables are a
# contract all four (arch, runtime) pairs carry, and the runner resolves its
# bare "runtime.h" to whichever Runtime it was built for. Declared twice rather
# than once with @runtime@ because the two runtimes keep their shared runtime.cpp
# at different levels of src, so there is no single path template — the same
# reason test_runtime_workers_publication above is a pair.
tmr_case(test_sim_callable_pool.cpp
    TIMEOUT 90
    SOURCES
        ${SIM_CALLABLE_POOL_SOURCES}
        ${SIMPLER_SRC}/@arch@/runtime/tensormap_and_ringbuffer/runtime/shared/runtime.cpp
    INCLUDES ${SIM_CALLABLE_POOL_INCLUDES}
    DEFINES
        SIMPLER_RUNTIME_NAME="tensormap_and_ringbuffer"
        FAKE_KERNEL_SO_PATH="$<TARGET_FILE:test_fake_child_kernel>"
    LINK    ${CMAKE_DL_LIBS}
    DEPENDS test_fake_child_kernel)

# pthread failure injection uses the ELF linker's wrapping support.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    foreach(arch a2a3 a5)
        foreach(runtime hbg tmr)
            target_link_options(test_${arch}_${runtime}_sim_callable_pool PRIVATE
                "-Wl,--wrap=pthread_setspecific" "-Wl,--wrap=pthread_key_create")
        endforeach()
    endforeach()
endif()

# One source, three builds differing only in how capture is switched on: the
# compile-time flag, the environment variable, and both. A separate process
# verifies the private pre-bind fallback before another test target binds its
# singleton to process-owned state.
function(add_device_phase_capture_test name host_strace device_strace expected)
    simpler_ut_add_target(NAME ${name}
        SOURCES
            test_device_phase_capture.cpp
            ${SIMPLER_COMMON_PLATFORM_DIR}/onboard/host/device_phase_capture.cpp
            ${SIMPLER_LOG_DIR}/host_log.cpp
        INCLUDES
            ${SIMPLER_COMMON_PLATFORM_DIR}/onboard/host
            ${SIMPLER_COMMON_PLATFORM_DIR}/include
            ${SIMPLER_SRC}/common/task_interface
            ${SIMPLER_LOG_DIR}
            ${SIMPLER_LOG_DIR}/include
        DEFINES
            SIMPLER_HOST_STRACE=${host_strace}
            EXPECT_CAPTURE_ENABLED=${expected}
        LABEL no_hardware)
    set_tests_properties(${name} PROPERTIES
        ENVIRONMENT "SIMPLER_DEVICE_STRACE_ENABLE=${device_strace}")
endfunction()

add_device_phase_capture_test(test_device_phase_capture 1 1 1)
add_device_phase_capture_test(test_device_phase_capture_env_off 1 0 0)
add_device_phase_capture_test(test_device_phase_capture_compile_off 0 1 0)

# ---------------------------------------------------------------------------
# Cases that repeat along an axis
# ---------------------------------------------------------------------------

platform_case(test_runtime_timeout_config.cpp PER_ARCH)
platform_case(test_device_time.cpp PER_ARCH)

# Both axes for all four PMU cases: the records they build carry the runtime's
# TaskId, so each resolves its bare "task_id.h" to the runtime it was built for.
platform_case(test_pmu_collector.cpp PER_ARCH PER_RUNTIME
    SOURCES
        ${SIMPLER_SRC}/@arch@/platform/shared/host/pmu_collector.cpp
        ${SIMPLER_SRC}/@arch@/platform/sim/host/profiling_copy.cpp)

simpler_pmu_arch_a5_define(pmu_collector)

platform_case(test_dfx_init_rollback.cpp PER_ARCH PER_RUNTIME
    SOURCES
        ${SIMPLER_SRC}/@arch@/platform/shared/host/pmu_collector.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/args_dump_collector.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/args_dump_retained_runs.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/chip_swimlane_collector.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/dep_gen_collector.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/dep_gen_retained_runs.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/scope_stats_collector.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/scope_stats_retained_runs.cpp)
simpler_pmu_arch_a5_define(dfx_init_rollback)

platform_case(test_pmu_finalize.cpp PER_ARCH PER_RUNTIME
    SOURCES
        ${SIMPLER_SRC}/@arch@/platform/shared/host/pmu_collector.cpp
        ${SIMPLER_SRC}/@arch@/platform/shared/aicpu/pmu_collector_aicpu.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/device_run_result_base_aicpu.cpp
        ${SIMPLER_SRC}/@arch@/platform/sim/host/profiling_copy.cpp)
simpler_pmu_arch_a5_define(pmu_finalize)

platform_case(test_pmu_run_identity.cpp PER_ARCH PER_RUNTIME
    SOURCES
        ${SIMPLER_SRC}/@arch@/platform/shared/host/pmu_collector.cpp
        ${SIMPLER_SRC}/@arch@/platform/shared/aicpu/pmu_collector_aicpu.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/device_run_result_base_aicpu.cpp
        ${SIMPLER_SRC}/@arch@/platform/sim/host/profiling_copy.cpp)
simpler_pmu_arch_a5_define(pmu_run_identity)

# Cross-run retention, off the same two sides: the real producer publishes into
# the real collector's threads, and the background writer merges and renames.
platform_case(test_pmu_retained_runs.cpp PER_ARCH PER_RUNTIME
    SOURCES
        ${SIMPLER_SRC}/@arch@/platform/shared/host/pmu_collector.cpp
        ${SIMPLER_SRC}/@arch@/platform/shared/aicpu/pmu_collector_aicpu.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/device_run_result_base_aicpu.cpp
        ${SIMPLER_SRC}/@arch@/platform/sim/host/profiling_copy.cpp)
simpler_pmu_arch_a5_define(pmu_retained_runs)

# The two production boundaries the case above does not reach: a pending run's
# frozen event/column set while a successor resets the live configuration, and
# the default path's begin-before-start order.
platform_case(test_pmu_frozen_config.cpp PER_ARCH PER_RUNTIME
    SOURCES
        ${SIMPLER_SRC}/@arch@/platform/shared/host/pmu_collector.cpp
        ${SIMPLER_SRC}/@arch@/platform/shared/aicpu/pmu_collector_aicpu.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/device_run_result_base_aicpu.cpp
        ${SIMPLER_SRC}/@arch@/platform/sim/host/profiling_copy.cpp)
simpler_pmu_arch_a5_define(pmu_frozen_config)

# The register half the three cases above leave out, over host blocks standing
# in for the per-core windows: which window a core's programming resolves to,
# and which control word each run leaves behind for the next run on that core.
platform_case(test_pmu_counting_window.cpp PER_ARCH PER_RUNTIME
    SOURCES
        ${SIMPLER_SRC}/@arch@/platform/shared/host/pmu_collector.cpp
        ${SIMPLER_SRC}/@arch@/platform/shared/aicpu/pmu_collector_aicpu.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/device_run_result_base_aicpu.cpp
        ${SIMPLER_SRC}/@arch@/platform/sim/host/profiling_copy.cpp)
simpler_pmu_arch_a5_define(pmu_counting_window)

# Both axes: the dump record carries the runtime's TaskId, so the case resolves
# its bare "task_id.h" to the runtime it was built for.
platform_case(test_args_dump_collector.cpp PER_ARCH PER_RUNTIME
    SOURCES
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/args_dump_collector.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/args_dump_retained_runs.cpp
        ${SIMPLER_SRC}/@arch@/platform/sim/host/profiling_copy.cpp)

platform_case(test_args_dump_ack_attribution.cpp PER_ARCH PER_RUNTIME
    SOURCES
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/args_dump_collector.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/args_dump_retained_runs.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/args_dump_aicpu.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/device_run_result_base_aicpu.cpp
        ${SIMPLER_SRC}/@arch@/platform/sim/host/profiling_copy.cpp)

platform_case(test_args_dump_ownership.cpp PER_ARCH PER_RUNTIME
    SOURCES
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/args_dump_collector.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/args_dump_retained_runs.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/args_dump_aicpu.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/device_run_result_base_aicpu.cpp
        ${SIMPLER_SRC}/@arch@/platform/sim/host/profiling_copy.cpp)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    foreach(arch a2a3 a5)
        foreach(runtime tmr hbg)
            target_link_options(test_${arch}_${runtime}_args_dump_ownership PRIVATE "-Wl,--wrap=pthread_mutex_lock")
        endforeach()
    endforeach()
endif()

platform_case(test_args_dump_retained_runs.cpp PER_ARCH PER_RUNTIME
    PYUT_EXPORT args_dump_retained_runs
    SOURCES
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/args_dump_collector.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/args_dump_retained_runs.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/args_dump_aicpu.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/device_run_result_base_aicpu.cpp
        ${SIMPLER_SRC}/@arch@/platform/sim/host/profiling_copy.cpp)

platform_case(test_args_dump_run_identity.cpp PER_ARCH PER_RUNTIME
    SOURCES
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/args_dump_collector.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/args_dump_retained_runs.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/args_dump_aicpu.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/device_run_result_base_aicpu.cpp
        ${SIMPLER_SRC}/@arch@/platform/sim/host/profiling_copy.cpp)

platform_case(test_args_dump_read_failure.cpp PER_ARCH PER_RUNTIME
    SOURCES
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/args_dump_collector.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/args_dump_retained_runs.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/args_dump_aicpu.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/device_run_result_base_aicpu.cpp)

platform_case(test_args_dump_resumable_producer.cpp PER_ARCH PER_RUNTIME
    SOURCES
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/args_dump_aicpu.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/device_run_result_base_aicpu.cpp)

# Per-run terminal evidence: the ArgsDump producer's own accounting, and the
# credit pool and bank array every collector's banks are reserved from. Both
# axes for the same reason as the cases above — the terminal is dimensioned by
# the arch's platform_config, and the records carry the runtime's TaskId.
platform_case(test_args_dump_run_terminal.cpp PER_ARCH PER_RUNTIME
    SOURCES
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/args_dump_aicpu.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/device_run_result_base_aicpu.cpp)

platform_case(test_diagnostic_run_credit.cpp PER_ARCH PER_RUNTIME)

# What a capacity refusal leaves behind at the real C boundary. The entry under
# test is the production sim `simpler_launch_run`, over the production sim
# runner base: the carrier whose phase is in question belongs to that entry, so
# a double placed above it would pass whichever branch the entry took.
#
# Declared twice for the reason `test_sim_callable_pool` is: the shared Runtime
# implementation sits at a different path in each runtime tree, so there is no
# one template, and the sim base resolves its bare `runtime.h` to whichever
# runtime it was built for.
set(CAPACITY_REFUSAL_SOURCES
    ${SIMPLER_COMMON_PLATFORM_DIR}/sim/host/c_api_shared.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/sim/host/device_runner_base.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/sim/host/memory_allocator.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/sim/sim_context/cpu_sim_context.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/args_dump_collector.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/args_dump_retained_runs.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/chip_swimlane_collector.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/dep_gen_collector.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/dep_gen_retained_runs.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/scope_stats_collector.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/scope_stats_retained_runs.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/host_graph_exporter.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/host_phase_records.cpp
    ${SIMPLER_SRC}/@arch@/platform/shared/host/pmu_collector.cpp
    ${SIMPLER_SRC}/@arch@/platform/sim/host/profiling_copy.cpp
    ${SIMPLER_SRC}/common/platform_comm/comm_sim.cpp
    ${HOST_LOG_TEST_SOURCES})
set(CAPACITY_REFUSAL_INCLUDES
    ${SIMPLER_COMMON_PLATFORM_DIR}/sim/host
    ${SIMPLER_COMMON_PLATFORM_DIR}/sim/sim_context
    ${SIMPLER_LOG_DIR}
    ${SIMPLER_SRC}/common/worker)

hbg_case(test_sim_region_banks.cpp
    SOURCES ${CAPACITY_REFUSAL_SOURCES} ${HBG_COMMON_SHARED_DIR}/runtime.cpp
    INCLUDES ${CAPACITY_REFUSAL_INCLUDES}
    DEFINES SIMPLER_RUNTIME_NAME="host_build_graph"
    LINK ${CMAKE_DL_LIBS})

tmr_case(test_sim_region_banks.cpp
    SOURCES ${CAPACITY_REFUSAL_SOURCES}
        ${SIMPLER_SRC}/@arch@/runtime/tensormap_and_ringbuffer/runtime/shared/runtime.cpp
    INCLUDES ${CAPACITY_REFUSAL_INCLUDES}
    DEFINES SIMPLER_RUNTIME_NAME="tensormap_and_ringbuffer"
    LINK ${CMAKE_DL_LIBS})

hbg_case(test_diagnostic_capacity_refusal_phase.cpp
    SOURCES
        ${CAPACITY_REFUSAL_SOURCES}
        ${HBG_COMMON_SHARED_DIR}/runtime.cpp
    INCLUDES ${CAPACITY_REFUSAL_INCLUDES}
    DEFINES  SIMPLER_RUNTIME_NAME="host_build_graph"
    LINK     ${CMAKE_DL_LIBS})

tmr_case(test_diagnostic_capacity_refusal_phase.cpp
    SOURCES
        ${CAPACITY_REFUSAL_SOURCES}
        ${SIMPLER_SRC}/@arch@/runtime/tensormap_and_ringbuffer/runtime/shared/runtime.cpp
    INCLUDES ${CAPACITY_REFUSAL_INCLUDES}
    DEFINES  SIMPLER_RUNTIME_NAME="tensormap_and_ringbuffer"
    LINK     ${CMAKE_DL_LIBS})

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    foreach(arch a2a3 a5)
        foreach(runtime hbg tmr)
            target_link_options(test_${arch}_${runtime}_diagnostic_capacity_refusal_phase PRIVATE
                "-Wl,--wrap=pthread_setspecific")
        endforeach()
    endforeach()
endif()

# What the preparation entry does with an argument dump the runtime beneath it
# has no producer for. Takes the capacity case's closure for the same reason:
# the decision is inside the production sim C entry, over the production runner
# base, so a double above the entry would pass whichever branch it took.
hbg_case(test_args_dump_capability_refusal.cpp
    SOURCES
        ${CAPACITY_REFUSAL_SOURCES}
        ${HBG_COMMON_SHARED_DIR}/runtime.cpp
    INCLUDES ${CAPACITY_REFUSAL_INCLUDES}
    DEFINES  SIMPLER_RUNTIME_NAME="host_build_graph"
    LINK     ${CMAKE_DL_LIBS})

tmr_case(test_args_dump_capability_refusal.cpp
    SOURCES
        ${CAPACITY_REFUSAL_SOURCES}
        ${SIMPLER_SRC}/@arch@/runtime/tensormap_and_ringbuffer/runtime/shared/runtime.cpp
    INCLUDES ${CAPACITY_REFUSAL_INCLUDES}
    DEFINES  SIMPLER_RUNTIME_NAME="tensormap_and_ringbuffer"
    LINK     ${CMAKE_DL_LIBS})

# Which of a refused admission's own notifications still reach a waiter. Takes
# the same closure as the case above — the runner base, every collector and the
# runtime whose descriptor it binds — because it drives the same admission and
# withdrawal, one layer below the C entry.
hbg_case(test_diagnostic_rollback_notification.cpp
    SOURCES
        ${CAPACITY_REFUSAL_SOURCES}
        ${HBG_COMMON_SHARED_DIR}/runtime.cpp
    INCLUDES ${CAPACITY_REFUSAL_INCLUDES}
    DEFINES  SIMPLER_RUNTIME_NAME="host_build_graph"
    LINK     ${CMAKE_DL_LIBS})

tmr_case(test_diagnostic_rollback_notification.cpp
    SOURCES
        ${CAPACITY_REFUSAL_SOURCES}
        ${SIMPLER_SRC}/@arch@/runtime/tensormap_and_ringbuffer/runtime/shared/runtime.cpp
    INCLUDES ${CAPACITY_REFUSAL_INCLUDES}
    DEFINES  SIMPLER_RUNTIME_NAME="tensormap_and_ringbuffer"
    LINK     ${CMAKE_DL_LIBS})



# What a failed run's terminal bank does per owner on the producer-stop proof,
# and the same decision through the runner's own teardown. Takes the capacity
# case's closure: the four collectors it drives are the runner base's own
# members, and the last two cases call that base's production boundary.
hbg_case(test_run_terminal_stop_settlement.cpp
    SOURCES
        ${CAPACITY_REFUSAL_SOURCES}
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/args_dump_aicpu.cpp
        ${HBG_COMMON_SHARED_DIR}/runtime.cpp
    INCLUDES ${CAPACITY_REFUSAL_INCLUDES}
    DEFINES  SIMPLER_RUNTIME_NAME="host_build_graph"
    LINK     ${CMAKE_DL_LIBS})

tmr_case(test_run_terminal_stop_settlement.cpp
    SOURCES
        ${CAPACITY_REFUSAL_SOURCES}
        ${SIMPLER_SRC}/@arch@/runtime/tensormap_and_ringbuffer/runtime/shared/runtime.cpp
    INCLUDES ${CAPACITY_REFUSAL_INCLUDES}
    DEFINES  SIMPLER_RUNTIME_NAME="tensormap_and_ringbuffer"
    LINK     ${CMAKE_DL_LIBS})

# Ordinary close uses the real runner boundary and the real AICPU producer.
hbg_case(test_args_dump_ordinary_close.cpp
    SOURCES
        ${CAPACITY_REFUSAL_SOURCES}
        ${HBG_COMMON_SHARED_DIR}/runtime.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/args_dump_aicpu.cpp
    INCLUDES ${CAPACITY_REFUSAL_INCLUDES}
    DEFINES  SIMPLER_RUNTIME_NAME="host_build_graph"
    LINK     ${CMAKE_DL_LIBS})

tmr_case(test_args_dump_ordinary_close.cpp
    SOURCES
        ${CAPACITY_REFUSAL_SOURCES}
        ${SIMPLER_SRC}/@arch@/runtime/tensormap_and_ringbuffer/runtime/shared/runtime.cpp
    INCLUDES ${CAPACITY_REFUSAL_INCLUDES}
    DEFINES  SIMPLER_RUNTIME_NAME="tensormap_and_ringbuffer"
    LINK     ${CMAKE_DL_LIBS})

# Both architectures use detached shadows to observe forbidden terminal reads.
set(SCOPE_STATS_ORDINARY_CLOSE_SOURCES ${CAPACITY_REFUSAL_SOURCES})
list(FILTER SCOPE_STATS_ORDINARY_CLOSE_SOURCES EXCLUDE REGEX "/sim/host/profiling_copy\\.cpp$")

hbg_case(test_scope_stats_ordinary_close.cpp
    SOURCES
        ${SCOPE_STATS_ORDINARY_CLOSE_SOURCES}
        ${HBG_COMMON_SHARED_DIR}/runtime.cpp
    INCLUDES ${CAPACITY_REFUSAL_INCLUDES}
    DEFINES  SIMPLER_RUNTIME_NAME="host_build_graph"
    LINK     ${CMAKE_DL_LIBS})

tmr_case(test_scope_stats_ordinary_close.cpp
    SOURCES
        ${SCOPE_STATS_ORDINARY_CLOSE_SOURCES}
        ${SIMPLER_SRC}/@arch@/runtime/tensormap_and_ringbuffer/runtime/shared/runtime.cpp
    INCLUDES ${CAPACITY_REFUSAL_INCLUDES}
    DEFINES  SIMPLER_RUNTIME_NAME="tensormap_and_ringbuffer"
    LINK     ${CMAKE_DL_LIBS})

# Each owner's own three answers to the all-or-nothing admission: which
# refusal is re-attemptable, whether withdrawing an identity it never admitted
# is exact, and whether a writer may still be reading its pools.
platform_case(test_diagnostic_admission.cpp PER_ARCH PER_RUNTIME
    SOURCES
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/args_dump_collector.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/args_dump_retained_runs.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/dep_gen_collector.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/dep_gen_retained_runs.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/scope_stats_collector.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/scope_stats_retained_runs.cpp
        ${SIMPLER_SRC}/@arch@/platform/sim/host/profiling_copy.cpp)

# Which callback each collector's bank array goes back through. All four host
# collectors in one case because the release policy is one policy; the arch's
# PMU collector is the only per-arch production source among them.
platform_case(test_run_terminal_release_policy.cpp PER_ARCH PER_RUNTIME
    SOURCES
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/args_dump_collector.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/args_dump_retained_runs.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/dep_gen_collector.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/dep_gen_retained_runs.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/scope_stats_collector.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/scope_stats_retained_runs.cpp
        ${SIMPLER_SRC}/@arch@/platform/shared/host/pmu_collector.cpp
        ${SIMPLER_SRC}/@arch@/platform/sim/host/profiling_copy.cpp)
simpler_pmu_arch_a5_define(run_terminal_release_policy)

# The two production sides every chip_swimlane case compiles — the host
# collector and the AICPU producer module — with the arch's sim regs and
# profiling copy under them. @arch@ expands per combination, in the factory.
# The six cases below all take this list; it is one list because they cover
# one pair of sides.
set(CHIP_SWIMLANE_CASE_SOURCES
    ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/chip_swimlane_collector.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/chip_swimlane_collector_aicpu.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/device_run_result_base_aicpu.cpp
    ${SIMPLER_SRC}/@arch@/platform/sim/aicpu/inner_platform_regs.cpp
    ${SIMPLER_SRC}/@arch@/platform/sim/host/profiling_copy.cpp)

# The collector pair carries both real sides: the host collector fills the bank
# and the AICPU producer module drives init -> complete_task -> flush, so a test
# can read the result back through the production host copy. The others read
# the retained per-run terminal snapshots, the AICore and handoff accounting,
# and the retained runs' receipt, seal, budget and control paths off those
# same two sides. Both axes: the swimlane record reaches the arch's
# platform_regs and scheduler_profiling as well as the runtime's task_id.
#
# The collector has a consumer outside ctest —
# tests/ut/py/test_swimlane_export_run_identity.py runs these binaries to feed
# the real Python parser real exporter bytes — and PYUT_EXPORT is what gives
# that consumer each build's path. That is a difference in who reads the
# target, not in the case's shape, which is why it stands alone: grouping
# asserts the cases are the same kind, and the other five are read by ctest
# alone.
platform_case(test_chip_swimlane_collector.cpp
    PER_ARCH PER_RUNTIME TIER aicpu
    PYUT_EXPORT chip_swimlane_collector
    SOURCES ${CHIP_SWIMLANE_CASE_SOURCES})

platform_cases(
    test_chip_swimlane_run_terminal.cpp
    test_chip_swimlane_run_terminal_consistency.cpp
    test_chip_swimlane_aicore_accounting.cpp
    test_chip_swimlane_handoff_accounting.cpp
    test_chip_swimlane_handoff_identity.cpp
    test_chip_swimlane_joined_diagnostics.cpp
    PER_ARCH PER_RUNTIME TIER aicpu
    SOURCES ${CHIP_SWIMLANE_CASE_SOURCES})

# The raw-window converter consumes the same real producer/export fixture.
platform_case(test_chip_swimlane_retained_runs.cpp
    PER_ARCH PER_RUNTIME TIER aicpu
    PYUT_EXPORT chip_swimlane_retained_runs
    SOURCES ${CHIP_SWIMLANE_CASE_SOURCES})
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    foreach(_arch IN ITEMS a2a3 a5)
        foreach(_rt IN ITEMS tmr hbg)
            target_link_options(test_${_arch}_${_rt}_chip_swimlane_retained_runs PRIVATE
                -Wl,--wrap=link
                -Wl,--wrap=pthread_mutex_lock
                -Wl,--wrap=_ZdlPvm
                -Wl,--wrap=_ZdlPv
                -Wl,--wrap=_ZnwmSt11align_val_t)
        endforeach()
    endforeach()
endif()

# Both axes, and neither is about what the case covers: the decision under test
# is header-only and arch-independent, but it names `ChipSwimlaneLevel` and
# `NativeRunPhase`, whose headers reach the runtime's own `task_id.h`. No
# collector sources — the header has no definitions to link.
platform_case(test_joined_diagnostic_eligibility.cpp PER_ARCH PER_RUNTIME)

# The exported run file, off the same two sides. Not PER_ARCH, and the reason
# is the case rather than what it covers: its golden is a captured artifact
# carrying that capture's own `clock_freq_hz` and `platform`, both of which the
# writer takes from the arch it was compiled for. Only a2a3 has been captured,
# so an a5 build compares a5's output against a2a3's file and fails on those
# two values.
#
# The writer itself is correct on a5 — the other five cases above cover it
# there, and an a5 build of this one differs from its golden in exactly those
# two fields and nothing else. Capturing an a5 golden is what this needs; until
# then a5 is uncovered here.
platform_case(test_chip_swimlane_run_export.cpp
    PER_RUNTIME TIER aicpu
    SOURCES
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/chip_swimlane_collector.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/chip_swimlane_collector_aicpu.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/device_run_result_base_aicpu.cpp
        ${SIMPLER_SRC}/@arch@/platform/sim/aicpu/inner_platform_regs.cpp
        ${SIMPLER_SRC}/@arch@/platform/sim/host/profiling_copy.cpp)

# The same two sides, reading the transport rather than the record: support/
# profiling_copy_fault.cpp defines the profiling_copy_* entry points the arch's
# sim copy supplies, and arms one device-to-host transfer to fail. Both are
# ordinary definitions, so this case takes that file in place of the production
# one its siblings above compile.
platform_case(test_chip_swimlane_run_terminal_transport.cpp
    PER_ARCH PER_RUNTIME TIER aicpu
    SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/support/profiling_copy_fault.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/chip_swimlane_collector.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/chip_swimlane_collector_aicpu.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/device_run_result_base_aicpu.cpp
        ${SIMPLER_SRC}/@arch@/platform/sim/aicpu/inner_platform_regs.cpp
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/support)

platform_case(test_host_phase_records.cpp PER_ARCH PER_RUNTIME
    SOURCES
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/host_phase_records.cpp)

# BARE: this one compiles the arch's sim AICore header, which reaches
# "common/platform_config.h" — a name both arches define. The case's own arch
# must come before the shared directory, which the common contract cannot
# express, so the case names its three directories in order instead.
platform_case(test_chip_swimlane_aicore.cpp PER_ARCH PER_RUNTIME BARE
    INCLUDES
        ${SIMPLER_SRC}/@arch@/platform/sim/aicore
        ${SIMPLER_SRC}/@arch@/platform/include
        ${SIMPLER_COMMON_PLATFORM_DIR}/include
        # a2a3's inner_kernel.h reaches aicore_teardown.h; last, so it cannot
        # shadow anything the arch directories above own.
        ${SIMPLER_SRC}/common/task_interface)

# The allocation/copy/attachment transport is CPU-backed; every ownership layer
# above it is the onboard production implementation, including native prepare.
file(GLOB NATIVE_ADMISSION_SHARED_HOST CONFIGURE_DEPENDS
    ${SIMPLER_COMMON_PLATFORM_DIR}/shared/host/*.cpp)
set(NATIVE_ADMISSION_SOURCES
    ${SIMPLER_SRC}/common/worker/chip_run_lane.cpp
    ${SIMPLER_SRC}/common/worker/chip_worker.cpp
    ${SIMPLER_SRC}/common/worker/native_submission_state.cpp
    ${SIMPLER_SRC}/common/worker/runtime_module.cpp
    ${SIMPLER_SRC}/common/worker/device_fault_monitor_host.cpp
    ${CMAKE_SOURCE_DIR}/support/native_admission/transport.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/chip_swimlane_collector_aicpu.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/onboard/host/device_runner_base.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/onboard/host/aicore_pmu_lease.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/onboard/host/soc_frequency.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/onboard/host/c_api_shared.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/onboard/host/device_runner_helpers.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/onboard/host/kernel_platform_ops.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/onboard/host/device_phase_capture.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/onboard/host/run_retention_probe.cpp
    ${SIMPLER_SRC}/@arch@/platform/onboard/host/context_preparation.cpp
    ${SIMPLER_SRC}/@arch@/platform/onboard/host/host_regs.cpp
    ${SIMPLER_SRC}/@arch@/platform/onboard/host/aicpu_affinity_select.cpp
    ${NATIVE_ADMISSION_SHARED_HOST}
    ${SIMPLER_SRC}/@arch@/platform/shared/host/pmu_collector.cpp
    ${SIMPLER_SRC}/@arch@/platform/sim/host/profiling_copy.cpp
    ${SIMPLER_SRC}/common/platform_comm/comm_sim.cpp
    ${SIMPLER_COMMON_PLATFORM_DIR}/sim/sim_context/cpu_sim_context.cpp
    ${SIMPLER_SRC}/common/log/host_log.cpp)
set(NATIVE_ADMISSION_INCLUDES
    ${CMAKE_SOURCE_DIR}/support/native_admission
    ${CMAKE_SOURCE_DIR}/support/kernel_args
    ${SIMPLER_SRC}/@arch@/platform/onboard/host
    ${SIMPLER_COMMON_PLATFORM_DIR}/onboard/host
    ${SIMPLER_COMMON_PLATFORM_DIR}/sim/sim_context
    ${SIMPLER_SRC}/common/log
    ${SIMPLER_SRC}/common/worker)
hbg_case(test_native_admission.cpp
    ${ONBOARD_ALLOCATOR_SOURCES}
    SOURCES ${NATIVE_ADMISSION_SOURCES}
        ${SIMPLER_LOG_DIR}/unified_log_host.cpp
        ${CMAKE_SOURCE_DIR}/support/native_admission/hbg_preparation.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/test_native_admission_hbg.cpp
        ${SIMPLER_SRC}/@arch@/runtime/host_build_graph/host/runtime_maker.cpp
        ${_hbg_orch_host_sources}
        ${HBG_HOST_DIR}/dep_gen_host_graph.cpp
        ${HBG_HOST_DIR}/host_phase_trace.cpp
        ${HBG_SHARED_RUNTIME_SOURCES}
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/args_dump_aicpu.cpp
    INCLUDES_BEFORE ${NATIVE_ADMISSION_INCLUDES}
    DEFINES SIMPLER_RUNTIME_NAME="host_build_graph"
    LINK @arch@_ut_support ${CMAKE_DL_LIBS})
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    foreach(_arch IN ITEMS a2a3 a5)
        target_sources(test_${_arch}_hbg_native_admission PRIVATE
            ${CMAKE_SOURCE_DIR}/../py/support/prepare_release_faults.cpp)
        target_compile_definitions(test_${_arch}_hbg_native_admission PRIVATE SIMPLER_TEST_LINKER_WRAP=1)
        target_link_options(test_${_arch}_hbg_native_admission PRIVATE
            "-Wl,--wrap=publish_run_image_impl" "-Wl,--wrap=release_run_bindings_impl")
    endforeach()
endif()
if(TARGET test_a5_hbg_native_admission)
    target_sources(test_a5_hbg_native_admission PRIVATE
        ${A5_HBG_CALENDAR_SOURCES}
        ${A5_HBG_DIR}/host/profiling.cpp)
endif()
tmr_case(test_native_admission.cpp
    ${ONBOARD_ALLOCATOR_SOURCES}
    SOURCES ${NATIVE_ADMISSION_SOURCES}
        ${CMAKE_SOURCE_DIR}/support/native_admission/tmr_preparation.cpp
        ${SIMPLER_SRC}/@arch@/runtime/tensormap_and_ringbuffer/host/runtime_maker.cpp
        ${TMR_SHARED_HOST_DIR}/worker_layout.cpp
        ${SIMPLER_SRC}/@arch@/runtime/tensormap_and_ringbuffer/runtime/shared/runtime.cpp
    INCLUDES_BEFORE ${NATIVE_ADMISSION_INCLUDES}
    DEFINES SIMPLER_RUNTIME_NAME="tensormap_and_ringbuffer"
    LINK @arch@_ut_support ${CMAKE_DL_LIBS})

add_library(native_observation_orch MODULE
    ${CMAKE_SOURCE_DIR}/support/native_admission/framework_observation_orch.cpp
    ${HBG_HOST_DIR}/orchestration/orch_binding.cpp)
target_include_directories(native_observation_orch PRIVATE
    ${SIMPLER_SRC}/common
    ${SIMPLER_SRC}/common/task_interface
    ${SIMPLER_COMMON_PLATFORM_DIR}/include
    ${SIMPLER_SRC}/common/host_build_graph)
foreach(_arch IN ITEMS a2a3 a5)
    foreach(_rt IN ITEMS tmr hbg)
        target_compile_definitions(test_${_arch}_${_rt}_native_admission PRIVATE
            NATIVE_OBSERVATION_ORCH_PATH="$<TARGET_FILE:native_observation_orch>")
        add_dependencies(test_${_arch}_${_rt}_native_admission native_observation_orch)
    endforeach()
endforeach()

# Native admission drives the real architecture launchers and PMU lease through SDK boundary stubs.
foreach(_arch IN ITEMS a2a3 a5)
    foreach(_rt IN ITEMS tmr hbg)
        target_sources(test_${_arch}_${_rt}_native_admission PRIVATE
            ${SIMPLER_SRC}/${_arch}/platform/onboard/host/device_runner.cpp)
        set_target_properties(test_${_arch}_${_rt}_native_admission PROPERTIES ENABLE_EXPORTS ON)
        if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
            target_link_options(test_${_arch}_${_rt}_native_admission PRIVATE -Wl,--wrap=_ZnwmSt11align_val_t)
        endif()
        if(_arch STREQUAL "a5")
            target_sources(test_${_arch}_${_rt}_native_admission PRIVATE
                ${SIMPLER_SRC}/a5/platform/onboard/host/aicpu_topology_probe.cpp
                ${SIMPLER_SRC}/a5/platform/onboard/host/scheduler_done_notifications.cpp
                ${SIMPLER_SRC}/a5/platform/shared/host/core_swimlane_retained_runs.cpp
                ${SIMPLER_SRC}/a5/platform/shared/host/core_swimlane_collector.cpp)
            target_include_directories(test_${_arch}_${_rt}_native_admission PRIVATE
                ${CMAKE_SOURCE_DIR}/a5/platform/support/core_swimlane_capture)
            set_tests_properties(test_${_arch}_${_rt}_native_admission PROPERTIES TIMEOUT 180)
            target_compile_definitions(test_${_arch}_${_rt}_native_admission PRIVATE CONTEXT_ARCH_A5=1)
        else()
            target_sources(test_${_arch}_${_rt}_native_admission PRIVATE
                ${SIMPLER_SRC}/a2a3/platform/onboard/host/aicpu_topology_probe.cpp)
        endif()
    endforeach()
endforeach()

# The lease's own case. Declared apart from the bulk list below because it needs
# the implementation compiled in, and because it resolves the driver's prof
# entry points through `dlsym(RTLD_DEFAULT, ...)`: ENABLE_EXPORTS puts this
# binary's own definitions of those names in the dynamic symbol table, which is
# what lets the case drive the refusal codes with no device and no CANN.
platform_single_case(test_aicore_pmu_lease.cpp
    SOURCES ${SIMPLER_COMMON_PLATFORM_DIR}/onboard/host/aicore_pmu_lease.cpp
    INCLUDES ${SIMPLER_COMMON_PLATFORM_DIR}/onboard/host)
set_target_properties(test_aicore_pmu_lease PROPERTIES ENABLE_EXPORTS ON)

# Bind the production HAL lookup to this executable. No driver or device is needed.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    platform_case(test_soc_frequency.cpp PER_ARCH PER_RUNTIME)
    foreach(_arch IN ITEMS a2a3 a5)
        foreach(_rt IN ITEMS tmr hbg)
            foreach(_case IN ITEMS soc_frequency chip_swimlane_retained_runs)
                set(_target test_${_arch}_${_rt}_${_case})
                target_sources(${_target} PRIVATE
                    ${SIMPLER_COMMON_PLATFORM_DIR}/onboard/host/soc_frequency.cpp
                    support/frequency_driver.cpp)
                target_include_directories(${_target} BEFORE PRIVATE ${CMAKE_SOURCE_DIR}/support/native_admission)
                target_link_libraries(${_target} PRIVATE ${CMAKE_DL_LIBS})
                set_target_properties(${_target} PROPERTIES ENABLE_EXPORTS ON)
                target_link_options(${_target} PRIVATE -Wl,--wrap=dlopen)
            endforeach()
        endforeach()
    endforeach()
else()
    simpler_ut_exclude_case(test_soc_frequency.cpp)
endif()

# The runtime status header selects the error catalogue from the platform include tree.
platform_cases(
    test_arena_replacement_transaction.cpp
    test_auto_admission.cpp
    test_context_lifecycle.cpp
    test_execution_mode_latch.cpp
    test_kernel_entry_validation.cpp
    test_prepared_run_resources.cpp
    test_queued_stream_waits.cpp
    test_retained_temp_bump.cpp
    test_run_caller_order.cpp
    test_run_completion_fence.cpp
    test_run_drain_result_separation.cpp
    test_run_outcome_decision.cpp
    test_run_stream_pair.cpp
    test_scratch_pool.cpp
    test_teardown_recorder.cpp
    test_workspace_manager.cpp
    test_workspace_staging.cpp
    PER_ARCH)

# ---------------------------------------------------------------------------
# Cases reaching neither the arch platform tree nor any runtime's image, so one
# build is every build. They are named here rather than swept up by a default,
# because SINGLE is a judgement about what a case reaches — the same judgement
# PER_ARCH and PER_RUNTIME are — and check_ut_cpp_axis.py verifies it by
# measurement: a case listed here that does open one of those trees is a
# reported gap, not a silent single build.
# ---------------------------------------------------------------------------
platform_single_case(test_domain_allocation_views.cpp
    SOURCES ${SIMPLER_SRC}/common/platform_comm/comm_sim.cpp)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_domain_allocation_views PRIVATE rt)
endif()

simpler_ut_cases(platform_single_case
    test_acl_hal_device.cpp
    test_caller_device_buffers.cpp
    test_native_invocation_completion.cpp
    test_device_buffer_owners.cpp
    test_device_fault_monitor.cpp
    test_device_health_state.cpp
    test_file_marker_handshake.cpp
    test_host_api.cpp
    test_retained_scheduler_storage.cpp
    test_teardown_proof.cpp
    test_worker_chip_orch_comm.cpp)

# ---------------------------------------------------------------------------
# Both axes are open in this directory and nothing about a file says which of
# them apply, so a case here is declared or it is refused — there is no default
# to fall into. Everywhere else the directory fixes the answer and its glob can
# supply it; here the answer is the case's own, and a glob that chose SINGLE
# for an unrecognised file would hand an unjudged case the very single build
# the keyword exists to make deliberate.
# ---------------------------------------------------------------------------
macro(platform_case_without_axes src)
    message(FATAL_ERROR
        "common/platform/${src} is built by no declaration in this "
        "CMakeLists.txt.\n\n"
        "This directory's cases cover src/common/platform, which the product "
        "compiles once per arch and once per runtime, so how many times the "
        "case is built is a property of what it reaches and cannot be "
        "defaulted. Declare it with the axes it varies over:\n\n"
        "  platform_case(${src} PER_ARCH)            reaches src/<arch>/platform\n"
        "  platform_case(${src} PER_RUNTIME)         reaches a per-runtime image source\n"
        "  platform_case(${src} PER_ARCH PER_RUNTIME)\n"
        "  platform_single_case(${src})              reaches neither\n\n"
        "Build it, then confirm the choice with `g++ -E -H` per "
        "docs/testing/adding-a-cpp-unit-test.md — "
        "tests/lint/check_ut_cpp_axis.py checks it the same way.")
endmacro()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    platform_single_case(test_module_thread_value.cpp)
    target_link_options(test_module_thread_value PRIVATE
        -Wl,--wrap=pthread_key_create -Wl,--wrap=pthread_key_delete -Wl,--wrap=pthread_setspecific)
else()
    simpler_ut_exclude_case(test_module_thread_value.cpp)
endif()

foreach(consumer module_thread_value_consumer module_thread_value_peer)
    add_library(${consumer} SHARED ${CMAKE_SOURCE_DIR}/common/support/module_thread_value_consumer.cpp)
    target_include_directories(${consumer} PRIVATE ${SIMPLER_COMMON_PLATFORM_DIR}/include)
    target_compile_options(${consumer} PRIVATE -fvisibility=hidden
        $<$<CXX_COMPILER_ID:GNU>:-fno-gnu-unique>)
    target_link_libraries(${consumer} PRIVATE pthread)
endforeach()
platform_single_case(test_module_thread_value_lifetime.cpp
    DEFINES TEST_MODULE_THREAD_VALUE_PATH="$<TARGET_FILE:module_thread_value_consumer>"
        TEST_MODULE_THREAD_VALUE_PEER_PATH="$<TARGET_FILE:module_thread_value_peer>"
    LINK ${CMAKE_DL_LIBS} DEPENDS module_thread_value_consumer module_thread_value_peer)

platform_single_case(test_aicpu_entry_gate.cpp
    SOURCES ${SIMPLER_COMMON_PLATFORM_DIR}/sim/aicpu/platform_aicpu_affinity.cpp)
platform_single_case(test_aicpu_filter_entry_gate.cpp
    SOURCES ${SIMPLER_COMMON_PLATFORM_DIR}/onboard/aicpu/platform_aicpu_affinity.cpp)
platform_case(test_aicpu_run_wall.cpp PER_ARCH TIER aicpu
    SOURCES ${SIMPLER_COMMON_PLATFORM_DIR}/onboard/aicpu/platform_aicpu_affinity.cpp
            ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/device_phase_aicpu.cpp)

set_tests_properties(test_aicpu_entry_gate test_aicpu_filter_entry_gate
    test_a2a3_aicpu_run_wall test_a5_aicpu_run_wall PROPERTIES TIMEOUT 15)

platform_single_case(test_native_invocation_entry.cpp
    SOURCES
        ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/device_run_result_base_aicpu.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/sim/aicpu/cache_ops.cpp
        ${SIMPLER_COMMON_PLATFORM_DIR}/sim/aicpu/platform_aicpu_affinity.cpp)
set_tests_properties(test_native_invocation_entry PROPERTIES TIMEOUT 15)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    platform_single_case(test_aicpu_affinity_tls.cpp
        SOURCES ${SIMPLER_SRC}/common/platform/onboard/aicpu/platform_aicpu_affinity.cpp
            ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/device_run_result_base_aicpu.cpp
            ${SIMPLER_COMMON_PLATFORM_DIR}/sim/aicpu/cache_ops.cpp)
    target_link_options(test_aicpu_affinity_tls PRIVATE
        -Wl,--wrap=pthread_setspecific -Wl,--wrap=pthread_key_create)
    set_tests_properties(test_aicpu_affinity_tls PROPERTIES TIMEOUT 20)
    simpler_ut_add_target(NAME test_aicpu_affinity_tls_sim
        SOURCES test_aicpu_affinity_tls.cpp
            ${SIMPLER_SRC}/common/platform/sim/aicpu/platform_aicpu_affinity.cpp
            ${SIMPLER_COMMON_PLATFORM_DIR}/shared/aicpu/device_run_result_base_aicpu.cpp
            ${SIMPLER_COMMON_PLATFORM_DIR}/sim/aicpu/cache_ops.cpp
        INCLUDES ${SIMPLER_SRC}/common/platform/include ${SIMPLER_SRC}/common/log/include
        LINK a2a3_ut_support
        LINK_OPTIONS -Wl,--wrap=pthread_setspecific -Wl,--wrap=pthread_key_create
        TIMEOUT 20 LABEL no_hardware)

else()
    simpler_ut_exclude_case(test_aicpu_affinity_tls.cpp)
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
platform_case(test_incore_dispatch.cpp PER_ARCH PER_RUNTIME
    INCLUDES_BEFORE ${CMAKE_CURRENT_SOURCE_DIR}/support/incore_dispatch
    INCLUDES ${SIMPLER_SRC}/@arch@/runtime/@runtime@/aicore
        ${SIMPLER_SRC}/@arch@/runtime/@runtime@/runtime
        ${SIMPLER_SRC}/@arch@/runtime/@runtime@/common
        ${SIMPLER_SRC}/@arch@/platform/sim/aicore)
target_compile_definitions(test_a5_hbg_incore_dispatch PRIVATE TEST_CALENDAR_DISPATCH=1)
foreach(arch a2a3 a5)
    foreach(tag hbg tmr)
        target_compile_options(test_${arch}_${tag}_incore_dispatch PRIVATE -ffunction-sections -fdata-sections)
        target_link_options(test_${arch}_${tag}_incore_dispatch PRIVATE -Wl,--gc-sections)
    endforeach()
endforeach()

platform_case(test_abort_aicore_startup.cpp PER_ARCH PER_RUNTIME
    SOURCES
        ${SIMPLER_SRC}/common/platform/shared/aicpu/device_run_result_base_aicpu.cpp
        ${SIMPLER_SRC}/@arch@/platform/shared/aicpu/platform_regs.cpp
        ${SIMPLER_SRC}/@arch@/platform/sim/aicpu/inner_platform_regs.cpp
        ${SIMPLER_SRC}/common/platform/sim/aicpu/device_time.cpp
        ${SIMPLER_SRC}/common/platform/sim/aicpu/cache_ops.cpp
        ${SIMPLER_SRC}/common/platform/onboard/aicpu/platform_aicpu_affinity.cpp
    INCLUDES ${SIMPLER_SRC}/@arch@/runtime/@runtime@/runtime
        ${SIMPLER_SRC}/@arch@/runtime/@runtime@/common
        ${SIMPLER_SRC}/@arch@/platform/sim/aicore
        ${SIMPLER_SRC}/common/platform/sim/aicpu)
foreach(arch a2a3 a5)
    foreach(tag hbg tmr)
        simpler_runtime_from_tag("${tag}" runtime)
        set(aicore_dir ${SIMPLER_SRC}/${arch}/runtime/${runtime}/aicore)
        if(arch STREQUAL "a5" AND tag STREQUAL "hbg")
            target_sources(test_a5_hbg_abort_aicore_startup PRIVATE
                ${aicore_dir}/entry.cpp
                ${aicore_dir}/unprofiled.cpp
                ${aicore_dir}/profiled.cpp
                ${aicore_dir}/task_profiled.cpp)
            target_compile_definitions(test_a5_hbg_abort_aicore_startup PRIVATE TEST_CALENDAR_STARTUP=1)
        else()
            target_sources(test_${arch}_${tag}_abort_aicore_startup PRIVATE ${aicore_dir}/aicore_executor.cpp)
        endif()
        target_link_options(test_${arch}_${tag}_abort_aicore_startup PRIVATE
            -Wl,--wrap=pthread_setspecific -Wl,--wrap=_Z29platform_aicore_exit_deadlinev)
        set_tests_properties(test_${arch}_${tag}_abort_aicore_startup PROPERTIES TIMEOUT 30)
    endforeach()
endforeach()
else()
    simpler_ut_exclude_case(test_incore_dispatch.cpp)
    simpler_ut_exclude_case(test_abort_aicore_startup.cpp)
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    platform_single_case(test_executor_binary_abi.cpp)
else()
    simpler_ut_exclude_case(test_executor_binary_abi.cpp)
endif()

simpler_ut_glob_cases(platform_case_without_axes)
