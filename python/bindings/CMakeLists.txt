# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# nanobind Python bindings for task_interface and distributed runtime

set(BINDING_SOURCES
    task_interface.cpp
)

list(TRANSFORM BINDING_SOURCES PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/")

set(HIERARCHICAL_SRC ${CMAKE_SOURCE_DIR}/src/common/hierarchical)

set(HIERARCHICAL_SOURCES
    ${HIERARCHICAL_SRC}/types.cpp
    ${HIERARCHICAL_SRC}/tensormap.cpp
    ${HIERARCHICAL_SRC}/ring.cpp
    ${HIERARCHICAL_SRC}/scope.cpp
    ${HIERARCHICAL_SRC}/remote_wire.cpp
    ${HIERARCHICAL_SRC}/remote_endpoint.cpp
    ${HIERARCHICAL_SRC}/mpi_direct_transport.cpp
    ${HIERARCHICAL_SRC}/orchestrator.cpp
    ${HIERARCHICAL_SRC}/worker_manager.cpp
    ${HIERARCHICAL_SRC}/scheduler.cpp
    ${HIERARCHICAL_SRC}/worker.cpp
)

# Stamp the source commit into the module so `simpler.task_interface` can refuse
# to run against a binding built from a different tree. Same notion of "which
# sources is this built from" as RuntimeBuilder._build_cache_stamp, and git for
# the same reason: mtimes do not survive a branch switch. Empty when git is
# unavailable (release tarball, no .git), which disables the check.
execute_process(
    COMMAND git rev-parse HEAD
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    OUTPUT_VARIABLE SIMPLER_BUILD_COMMIT
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
)

nanobind_add_module(_task_interface NOMINSIZE ${BINDING_SOURCES} ${HIERARCHICAL_SOURCES})
target_include_directories(_task_interface PRIVATE ${CMAKE_SOURCE_DIR}/src/common/platform_comm)

target_compile_definitions(_task_interface PRIVATE
    SIMPLER_BUILD_COMMIT="${SIMPLER_BUILD_COMMIT}"
)

target_sources(_task_interface PRIVATE
    ${CMAKE_SOURCE_DIR}/src/common/worker/chip_worker.cpp
    ${CMAKE_SOURCE_DIR}/src/common/worker/native_submission_state.cpp
    ${CMAKE_SOURCE_DIR}/src/common/worker/runtime_module.cpp
    ${CMAKE_SOURCE_DIR}/src/common/worker/chip_run_lane.cpp
    ${CMAKE_SOURCE_DIR}/src/common/worker/device_fault_monitor_host.cpp
    ${CMAKE_SOURCE_DIR}/src/common/log/host_log.cpp
    ${CMAKE_SOURCE_DIR}/src/common/log/unified_log_host.cpp
    # Host-side assert_impl / get_stacktrace for the unified Tensor's
    # always_assert (Tensor::make -> init_external). The binding does not link
    # the runtime orchestration/common.cpp that provides these for runtime .so.
    ${CMAKE_SOURCE_DIR}/src/common/task_interface/assert_compat.cpp
    ${CMAKE_SOURCE_DIR}/src/common/task_interface/group_task_args.cpp
)

target_include_directories(_task_interface PRIVATE
    ${CMAKE_SOURCE_DIR}/src/common
    ${CMAKE_SOURCE_DIR}/src/common/task_interface
    ${CMAKE_SOURCE_DIR}/src/common/worker
    ${CMAKE_SOURCE_DIR}/src/common/hierarchical
    ${CMAKE_SOURCE_DIR}/src/common/platform/include
    ${CMAKE_SOURCE_DIR}/src/common/platform/include/common
    ${CMAKE_SOURCE_DIR}/src/common/platform/include/host
    ${CMAKE_SOURCE_DIR}/src/common/log/include
    ${CMAKE_SOURCE_DIR}/src/wse/platform/include
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(_task_interface PRIVATE ${CMAKE_DL_LIBS} pthread)

# The ordinary mailbox runtime builds without an MPI installation.
option(SIMPLER_NATIVE_MPI "Build native Direct MPI controller progress when MPI is available" ON)
if(SIMPLER_NATIVE_MPI)
    set(MPI_CXX_SKIP_MPICXX TRUE)
    find_package(MPI QUIET COMPONENTS CXX)
    if(MPI_CXX_FOUND)
        target_sources(_task_interface PRIVATE ${HIERARCHICAL_SRC}/mpi_direct_progress.cpp)
        target_compile_definitions(_task_interface PRIVATE SIMPLER_NATIVE_MPI)
        target_link_libraries(_task_interface PRIVATE MPI::MPI_CXX)
    endif()
endif()

# POSIX shm_open / shm_unlink (used by worker_manager.cpp broadcast_register) live
# in librt on glibc < 2.34 and in libSystem on macOS. glibc 2.34+ folded librt
# into libc, so -lrt is a no-op there but harmless (and required for older glibc).
if(UNIX AND NOT APPLE)
    target_link_libraries(_task_interface PRIVATE rt)
endif()

if(SKBUILD_MODE)
    install(TARGETS _task_interface DESTINATION .)
else()
    set_target_properties(_task_interface PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/python
    )
endif()
