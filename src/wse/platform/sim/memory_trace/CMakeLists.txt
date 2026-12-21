# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
cmake_minimum_required(VERSION 3.16)
project(wse_memory_trace LANGUAGES C CXX)
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
    message(FATAL_ERROR "WSE memory capture supports Linux AArch64 CPU ELF files")
endif()
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type for the WSE memory collector" FORCE)
endif()
find_package(DynamoRIO REQUIRED)
add_library(wse_memory_trace SHARED memory_trace.cpp)
target_compile_features(wse_memory_trace PRIVATE cxx_std_17)
target_include_directories(wse_memory_trace PRIVATE ../../include)
configure_DynamoRIO_client(wse_memory_trace)
foreach(extension drmgr drutil drwrap)
    use_DynamoRIO_extension(wse_memory_trace ${extension})
endforeach()
