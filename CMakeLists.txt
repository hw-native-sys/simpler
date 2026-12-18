# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
cmake_minimum_required(VERSION 3.15)

# Support both scikit-build and native CMake builds
if(DEFINED SKBUILD_PROJECT_NAME)
    project(${SKBUILD_PROJECT_NAME} VERSION ${SKBUILD_PROJECT_VERSION})
    set(SKBUILD_MODE ON)
else()
    project(simpler VERSION 0.1.0)
    set(SKBUILD_MODE OFF)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Find Python and nanobind
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(nanobind CONFIG QUIET)
if(NOT nanobind_FOUND)
    # Python-visible packages outside the venv may not be CMake search prefixes.
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        RESULT_VARIABLE _nanobind_query_status
        OUTPUT_VARIABLE nanobind_ROOT
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_VARIABLE _nanobind_query_error
    )
    if(NOT _nanobind_query_status EQUAL 0 OR nanobind_ROOT STREQUAL "")
        message(FATAL_ERROR
            "Cannot locate nanobind for ${Python_EXECUTABLE}: ${_nanobind_query_error}"
        )
    endif()
    find_package(nanobind CONFIG REQUIRED)
endif()

# Include Python bindings
add_subdirectory(python/bindings)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_path(URMA_INCLUDE_DIR ub/umdk/urma/urma_api.h)
    find_library(URMA_LIBRARY urma)
    if(URMA_INCLUDE_DIR AND URMA_LIBRARY)
        add_subdirectory(tools/region_urma)
    endif()
endif()

# Compiler sanitizer for host-compiled targets (sim runtime/kernels and the
# onboard host runtime). Default `none`. Preset (asan/ubsan/tsan) or a raw
# -fsanitize token list. Enable at `pip install` time via
#   pip install --no-build-isolation --config-settings=cmake.define.SIMPLER_SANITIZER=asan .
set(SIMPLER_SANITIZER "none" CACHE STRING
    "Sanitizer for host targets during install (none/asan/ubsan/tsan)")

# Pre-build runtime binaries (persistent build dirs for incremental compilation)
set(_SIMPLER_BUILD_RUNTIMES_COMMAND
    ${Python_EXECUTABLE}
    ${CMAKE_SOURCE_DIR}/simpler_setup/build_runtimes.py
    --lib-dir ${CMAKE_SOURCE_DIR}/build/lib
    --cache-dir ${CMAKE_SOURCE_DIR}/build/cache
    --sanitizer ${SIMPLER_SANITIZER}
)
add_custom_target(build_runtimes ALL
    COMMAND ${_SIMPLER_BUILD_RUNTIMES_COMMAND}
    COMMENT "Building runtime binaries (incremental)..."
)
foreach(_platform IN ITEMS a2a3sim a5sim wsesim a2a3 a5)
    add_custom_target(build_runtimes_${_platform}
        COMMAND ${_SIMPLER_BUILD_RUNTIMES_COMMAND} --platforms ${_platform}
        COMMENT "Building ${_platform} runtime binaries (incremental)..."
    )
    add_custom_target(build_package_${_platform}
        DEPENDS _task_interface build_runtimes_${_platform}
    )
endforeach()
add_custom_target(build_runtimes_sim
    COMMAND ${_SIMPLER_BUILD_RUNTIMES_COMMAND} --platforms a2a3sim a5sim wsesim
    COMMENT "Building sim runtime binaries (incremental)..."
)
add_custom_target(build_package_sim
    DEPENDS _task_interface build_runtimes_sim
)

if(SKBUILD_MODE)
    install(DIRECTORY ${CMAKE_SOURCE_DIR}/src/
            DESTINATION simpler_setup/_assets/src
            PATTERN "__pycache__" EXCLUDE
            PATTERN "*.pyc" EXCLUDE
            PATTERN "*.pyo" EXCLUDE
            PATTERN "compile_commands.json" EXCLUDE)
    # The platform CMakeLists include these through SIMPLER_CMAKE_DIR, which
    # runtime_compiler.py resolves to PROJECT_ROOT/cmake — the installed
    # simpler_setup/_assets/cmake in a wheel. All four are reachable from a
    # platform configure: host_log_sources.cmake and profiling_config.cmake are
    # included unconditionally, profiling_config.cmake configures
    # profiling_build_config.h.in, and sanitizers.cmake is included when a
    # sanitizer build is requested.
    install(DIRECTORY ${CMAKE_SOURCE_DIR}/cmake/
            DESTINATION simpler_setup/_assets/cmake)
    install(DIRECTORY ${CMAKE_SOURCE_DIR}/build/lib/
            DESTINATION simpler_setup/_assets/build/lib
            OPTIONAL
            # The standalone logger is not a package artifact; every host
            # consumer compiles its own logging implementation.
            PATTERN "libsimpler_log.so" EXCLUDE
            PATTERN "*.lock" EXCLUDE)
    if(EXISTS "${CMAKE_SOURCE_DIR}/pto_isa.pin")
        install(FILES ${CMAKE_SOURCE_DIR}/pto_isa.pin
                DESTINATION simpler_setup/_assets)
    endif()
    configure_file(
        "${CMAKE_SOURCE_DIR}/cmake/install_simpler_pin.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/install_simpler_pin.cmake"
        @ONLY)
    install(SCRIPT "${CMAKE_CURRENT_BINARY_DIR}/install_simpler_pin.cmake")
endif()
