# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
#
# Tests for src/common/runtime_status/.
#
simpler_ut_runtime_case(tmr test_error_code_names.cpp NO_OBJS)
simpler_ut_runtime_case(hbg test_error_code_names.cpp NO_OBJS)
simpler_ut_runtime_case(tmr test_run_error.cpp NO_OBJS SOURCES ${CMAKE_SOURCE_DIR}/support/unified_log_stubs.cpp)
simpler_ut_runtime_case(hbg test_run_error.cpp NO_OBJS SOURCES ${CMAKE_SOURCE_DIR}/support/unified_log_stubs.cpp)
