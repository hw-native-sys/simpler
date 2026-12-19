# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

macro(a5_hardware_case src)
    simpler_ut_plain_case(${src}
        INCLUDES ${ASCEND_HOME_PATH}/include
        LINK ${ASCENDCL_LIB}
        LABEL requires_hardware_a5
        RESOURCES "npus:1"
        ${ARGN})
endmacro()

# The in-lane batch interpreter is only compiled by the device compiler.
simpler_ut_includes(a5 host_build_graph aicore window_includes)
list(APPEND window_includes ${A5_HBG_DIR}/aicore ${SIMPLER_SRC}/a5/runtime ${SIMPLER_SRC}/a5/platform/onboard/aicore)
list(TRANSFORM window_includes PREPEND "-I")
set(window_source "${CMAKE_CURRENT_SOURCE_DIR}/support/validation_window.cpp")
set(window_elf "${CMAKE_CURRENT_BINARY_DIR}/validation_window.o")
foreach(engine cube vec)
    set(window_part "${CMAKE_CURRENT_BINARY_DIR}/validation_window_${engine}.o")
    list(APPEND window_parts "${window_part}")
    add_custom_command(OUTPUT "${window_part}"
        COMMAND "${ASCEND_HOME_PATH}/bin/ccec" -c -O3 -std=c++17 -x cce --cce-aicore-only
            --cce-aicore-arch=dav-c310-${engine} -mllvm -cce-aicore-stack-size=0x8000
            -mllvm -cce-aicore-function-stack-size=0x8000 -mllvm -cce-aicore-record-overflow=false
            -mllvm -cce-aicore-addr-transform -mllvm -cce-aicore-dcci-insert-for-scalar=false ${window_includes}
            -MD -MF "${window_part}.d" -o "${window_part}" "${window_source}"
        DEPENDS "${window_source}" DEPFILE "${window_part}.d" VERBATIM)
endforeach()
add_custom_command(OUTPUT "${window_elf}"
    COMMAND "${ASCEND_HOME_PATH}/bin/ld.lld" -m aicorelinux -Ttext=0 -static -n -o "${window_elf}" ${window_parts}
    DEPENDS ${window_parts} VERBATIM)
add_custom_target(validation_window_elf DEPENDS "${window_elf}")
a5_hardware_case(test_a5_validation_window.cpp ARCH a5 RUNTIME host_build_graph
    INCLUDES ${ASCEND_HOME_PATH}/pkg_inc ${ASCEND_HOME_PATH}/pkg_inc/runtime ${SIMPLER_SRC}/a5/runtime
    LINK ${RUNTIME_LIB} DEPENDS validation_window_elf DEFINES VALIDATION_WINDOW_ELF="${window_elf}")

simpler_ut_glob_cases(a5_hardware_case)
