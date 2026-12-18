# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

simpler_ut_includes(a6 host_build_graph host _calendar)
set(_host ${SIMPLER_SRC}/a6/runtime/host_build_graph/host)
simpler_ut_add_target(NAME test_a6_hbg_calendar_groups
    SOURCES test_hbg_calendar_groups.cpp
        ${_host}/calendar_barriers.cpp ${_host}/calendar_bind.cpp ${_host}/calendar_image.cpp
        ${_host}/calendar_protocol_score.cpp ${_host}/calendar_template.cpp
        ${HOST_LOG_TEST_SOURCES}
    INCLUDES ${_calendar}
    LABEL no_hardware)
