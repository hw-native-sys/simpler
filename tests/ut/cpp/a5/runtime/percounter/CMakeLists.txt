# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
#

# Quoted includes in lane_loop.h and calendar_bind.cpp must see the same
# private headers as the prototype. Stage the unit test's inputs together.
set(pc_src "${SIMPLER_SRC}/a5/runtime/percounter")
set(pc_stage "${CMAKE_CURRENT_BINARY_DIR}/runtime_sources")
file(GLOB_RECURSE headers CONFIGURE_DEPENDS RELATIVE "${A5_HBG_DIR}" "${A5_HBG_DIR}/*.h")
set(inputs ${headers})
set(sources)
foreach(source IN LISTS A5_HBG_CALENDAR_SOURCES)
    file(RELATIVE_PATH path "${A5_HBG_DIR}" "${source}")
    list(APPEND inputs "${path}")
    list(APPEND sources "${pc_stage}/${path}")
endforeach()
foreach(path IN LISTS inputs)
    if(EXISTS "${pc_src}/${path}")
        configure_file("${pc_src}/${path}" "${pc_stage}/${path}" COPYONLY)
    else()
        configure_file("${A5_HBG_DIR}/${path}" "${pc_stage}/${path}" COPYONLY)
    endif()
endforeach()

simpler_ut_add_target(NAME test_a5_percounter_calendar_execution ARCH a5 RUNTIME host_build_graph
    SOURCES test_hbg_calendar_execution.cpp ../host_build_graph/test_hbg_calendar_profile_events.cpp ${sources}
    INCLUDES_BEFORE "${pc_stage}" "${pc_stage}/aicore" "${pc_stage}/host" "${pc_stage}/runtime"
    INCLUDES "${SIMPLER_SRC}/a5/platform/sim/aicore"
    DEFINES __CPU_SIM
    TIMEOUT 20)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_include_directories(test_a5_percounter_calendar_execution PRIVATE ${SIMPLER_COMMON_PLATFORM_DIR}/sim/aicpu)
    target_link_options(test_a5_percounter_calendar_execution PRIVATE -Wl,--wrap=sched_yield)
endif()
