# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
#
# Tests for src/common/worker/.

# The worker headers are reached by bare name, and CMAKE_SOURCE_DIR puts the
# shared test fixtures under common/support/ on the path by their own prefix.
macro(worker_case src)
    simpler_ut_plain_case(${src}
        INCLUDES ${SIMPLER_SRC}/common/worker ${CMAKE_SOURCE_DIR}
        LABEL no_hardware ${ARGN})
endmacro()

add_library(runtime_module_fixture MODULE ${CMAKE_SOURCE_DIR}/support/runtime_module_fixture.cpp)
worker_case(test_runtime_module.cpp
    SOURCES ${SIMPLER_SRC}/common/worker/runtime_module.cpp
    DEFINES RUNTIME_MODULE_FIXTURE_PATH="$<TARGET_FILE:runtime_module_fixture>"
    DEPENDS runtime_module_fixture
    LINK ${CMAKE_DL_LIBS})

worker_case(test_queued_submission.cpp
    INCLUDES ${SIMPLER_SRC}/common ${SIMPLER_SRC}/wse/platform/include)

simpler_ut_glob_cases(worker_case)
